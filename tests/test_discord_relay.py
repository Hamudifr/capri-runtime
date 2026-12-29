"""Deterministic tests for the bounded Discord relay contract."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from capri_runtime import discord_relay


WEBHOOK = (
    "https://discord.com/api/webhooks/"
    "123456789012345678/"
    + "a" * 68
)
MESSAGE_ID = "123456789012345678"


class DiscordWebhookValidationTests(unittest.TestCase):
    def test_accepts_canonical_discord_webhook_url(self):
        self.assertEqual(discord_relay.validate_webhook_url(WEBHOOK), WEBHOOK)

    def test_accepts_explicit_standard_https_port(self):
        explicit_port = WEBHOOK.replace("https://discord.com", "https://discord.com:443")
        self.assertEqual(discord_relay.validate_webhook_url(explicit_port), explicit_port)

    def test_rejects_non_discord_or_ambiguous_destinations(self):
        suffix = "/api/webhooks/123456789012345678/" + "a" * 68
        invalid = (
            "http://discord.com" + suffix,
            "https://discord.com.evil.example" + suffix,
            "https://evil.example" + suffix,
            "https://user@discord.com" + suffix,
            "https://discord.com:8443" + suffix,
            "https://localhost" + suffix,
            "https://127.0.0.1" + suffix,
            "https://discord.com" + suffix + "?wait=true",
            "https://discord.com" + suffix + "#fragment",
            "https://discord.com/api/v10/webhooks/123456789012345678/" + "a" * 68,
            "https://discord.com/other/123456789012345678/" + "a" * 68,
            " https://discord.com" + suffix,
            "https://discord.com" + suffix.replace("a" * 68, "bad/token"),
        )
        for candidate in invalid:
            with self.subTest(candidate=candidate[:48]):
                with self.assertRaises(discord_relay.DiscordRelayError):
                    discord_relay.validate_webhook_url(candidate)

    def test_invalid_url_error_does_not_echo_secret(self):
        with self.assertRaises(discord_relay.DiscordRelayError) as raised:
            discord_relay.validate_webhook_url("https://evil.example/" + "secret-token")
        self.assertNotIn("secret-token", str(raised.exception))


class DiscordPayloadAndResponseTests(unittest.TestCase):
    def test_accepts_exactly_2000_characters_and_disables_mentions(self):
        payload = discord_relay.build_payload("x" * 2_000, "Capri")
        self.assertEqual(len(payload["content"]), 2_000)
        self.assertEqual(payload["allowed_mentions"], {"parse": []})
        self.assertEqual(payload["username"], "Capri")

    def test_rejects_2001_characters_and_empty_content(self):
        for content in ("x" * 2_001, ""):
            with self.subTest(length=len(content)):
                with self.assertRaises(discord_relay.DiscordRelayError):
                    discord_relay.build_payload(content)

    def test_rejects_invalid_username(self):
        with self.assertRaises(discord_relay.DiscordRelayError):
            discord_relay.build_payload("hello", "u" * 81)

    def test_accepts_only_http_200_with_a_valid_message_id(self):
        body = json.dumps({"id": MESSAGE_ID, "content": "not logged"}).encode()
        self.assertEqual(discord_relay.validate_response(200, body), MESSAGE_ID)

    def test_rejects_204_redirects_and_error_statuses(self):
        body = b'{"id":"' + MESSAGE_ID.encode() + b'"}'
        for status in (204, 301, 302, 400, 429, 500):
            with self.subTest(status=status):
                with self.assertRaises(discord_relay.DiscordRelayError):
                    discord_relay.validate_response(status, body)

    def test_rejects_malformed_or_unverifiable_message_objects(self):
        invalid_bodies = (
            b"not-json",
            b"[]",
            b"{}",
            b'{"id":123456789012345678}',
            b'{"id":"not-a-snowflake"}',
            b'{"id":"' + MESSAGE_ID.encode() + b'"} trailing',
            b"x" * (discord_relay.MAX_RESPONSE_BYTES + 1),
        )
        for body in invalid_bodies:
            with self.subTest(body_length=len(body)):
                with self.assertRaises(discord_relay.DiscordRelayError):
                    discord_relay.validate_response(200, body)


class DiscordDeliveryTests(unittest.TestCase):
    def test_delivery_uses_wait_true_bounded_timeouts_and_no_redirect_flag(self):
        def fake_run(command, **kwargs):
            response_path = command[command.index("--output") + 1]
            Path(response_path).write_bytes(
                json.dumps({"id": MESSAGE_ID}).encode("utf-8")
            )
            return subprocess.CompletedProcess(command, 0, stdout=b"200", stderr=b"")

        with patch.object(discord_relay.subprocess, "run", side_effect=fake_run) as run:
            self.assertEqual(
                discord_relay.deliver(WEBHOOK, "hello", "Capri"),
                MESSAGE_ID,
            )

        command = run.call_args.args[0]
        kwargs = run.call_args.kwargs
        self.assertIn(WEBHOOK + "?wait=true", command)
        self.assertEqual(command[command.index("--connect-timeout") + 1], "5")
        self.assertEqual(command[command.index("--max-time") + 1], "20")
        self.assertEqual(command[command.index("--noproxy") + 1], "*")
        self.assertNotIn("--location", command)
        self.assertNotIn("-L", command)
        self.assertEqual(kwargs["timeout"], 25)
        payload = json.loads(kwargs["input"].decode("utf-8"))
        self.assertEqual(payload["allowed_mentions"], {"parse": []})
        self.assertEqual(kwargs["stdout"], subprocess.PIPE)
        self.assertEqual(kwargs["stderr"], subprocess.PIPE)

    def test_invalid_destination_fails_before_network_call(self):
        with patch.object(discord_relay.subprocess, "run") as run:
            with self.assertRaises(discord_relay.DiscordRelayError):
                discord_relay.deliver("https://example.com/hook", "hello")
        run.assert_not_called()

    def test_204_is_not_treated_as_delivery_success(self):
        def fake_run(command, **kwargs):
            response_path = command[command.index("--output") + 1]
            Path(response_path).write_bytes(b"")
            return subprocess.CompletedProcess(command, 0, stdout=b"204", stderr=b"")

        with patch.object(discord_relay.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(discord_relay.DiscordRelayError):
                discord_relay.deliver(WEBHOOK, "hello")

    def test_timeout_fails_without_exposing_the_webhook(self):
        with patch.object(
            discord_relay.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired("curl", 25),
        ):
            with self.assertRaises(discord_relay.DiscordRelayError) as raised:
                discord_relay.deliver(WEBHOOK, "hello")
        self.assertNotIn(WEBHOOK, str(raised.exception))

    def test_missing_secret_fails_closed_before_network_and_logs_no_input(self):
        with patch.dict(
            os.environ,
            {"DISCORD_WEBHOOK_URL": "", "CONTENT": "hello", "USERNAME": ""},
        ):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                with patch.object(discord_relay.subprocess, "run") as run:
                    result = discord_relay.main()
        self.assertEqual(result, 1)
        run.assert_not_called()
        self.assertNotIn(WEBHOOK, output.getvalue())

    def test_success_output_does_not_include_message_id(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            with patch.object(discord_relay, "deliver", return_value=MESSAGE_ID):
                result = discord_relay.main()
        self.assertEqual(result, 0)
        self.assertNotIn(MESSAGE_ID, output.getvalue())

    def test_workflow_uses_secret_and_has_no_public_issue_diagnostic(self):
        # Secret workflow stays in Hamudifr/Capri; its knowledge.yml runs
        # this test with CAPRI_KNOWLEDGE_ROOT set.
        knowledge = os.environ.get("CAPRI_KNOWLEDGE_ROOT")
        if not knowledge:
            self.skipTest("knowledge root not provided; proof runs in Capri knowledge.yml")
        workflow = (
            Path(knowledge)
            / ".github"
            / "workflows"
            / "discord-relay.yml"
        ).read_text(encoding="utf-8")
        self.assertIn("DISCORD_WEBHOOK_URL: ${{ secrets.DISCORD_WEBHOOK_URL }}", workflow)
        self.assertIn("permissions: {}", workflow)
        self.assertIn("github.ref == 'refs/heads/main'", workflow)
        self.assertIn(
            "https://raw.githubusercontent.com/Hamudifr/capri-runtime/${RUNTIME_SHA}/capri_runtime/discord_relay.py",
            workflow,
        )
        self.assertIn(r"^[0-9a-f]{40}$", workflow)
        self.assertNotIn("actions/checkout", workflow)
        self.assertNotIn("contents: read", workflow)
        self.assertNotIn("inputs.webhook", workflow)
        self.assertNotIn("webhook:", workflow)
        self.assertNotIn("gh issue create", workflow)
        self.assertNotIn("Report to Issue", workflow)
        fetch_step = workflow.split("Fetch helper from pinned capri-runtime revision", 1)[1].split(
            "Deliver verified Discord message", 1
        )[0]
        self.assertNotIn("DISCORD_WEBHOOK_URL", fetch_step)


if __name__ == "__main__":
    unittest.main()
