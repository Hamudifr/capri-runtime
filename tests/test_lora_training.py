import unittest

from capri_core.learning import LearningDataError
from capri_core.lora_training import _tokenize_example


class FakeTokenizer:
    chat_template = None
    eos_token_id = 99

    def encode(self, text, add_special_tokens):
        return [1, 2] if add_special_tokens else [3, 4]


class FakeChatTokenizer:
    chat_template = "test-template"
    eos_token_id = 99

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        if len(messages) == 1:
            return [10, 11, 12]
        return [10, 11, 12, 13, 14]


class LoRATokenizationTests(unittest.TestCase):
    def test_loss_is_masked_for_prompt_and_applied_only_to_completion(self):
        encoded = _tokenize_example(FakeTokenizer(), "question", "answer", 16)
        self.assertEqual(encoded["input_ids"], [1, 2, 3, 4, 99])
        self.assertEqual(encoded["labels"], [-100, -100, 3, 4, 99])

    def test_chat_template_prefix_is_masked(self):
        encoded = _tokenize_example(FakeChatTokenizer(), "question", "answer", 16)
        self.assertEqual(encoded["input_ids"], [10, 11, 12, 13, 14, 99])
        self.assertEqual(encoded["labels"], [-100, -100, -100, 13, 14, 99])

    def test_long_prompt_is_truncated_before_completion(self):
        encoded = _tokenize_example(FakeTokenizer(), "question", "answer", 4)
        self.assertEqual(encoded["input_ids"], [2, 3, 4, 99])
        self.assertEqual(encoded["labels"], [-100, 3, 4, 99])

    def test_empty_completion_is_rejected(self):
        class EmptyTokenizer(FakeTokenizer):
            def encode(self, text, add_special_tokens):
                return [1] if add_special_tokens else []

        with self.assertRaises(LearningDataError):
            _tokenize_example(EmptyTokenizer(), "question", "", 16)

    def test_chat_template_must_preserve_prompt_prefix(self):
        class InvalidChatTokenizer(FakeChatTokenizer):
            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
                return [1, 2] if len(messages) == 1 else [9, 8, 7]

        with self.assertRaises(LearningDataError):
            _tokenize_example(InvalidChatTokenizer(), "question", "answer", 16)


if __name__ == "__main__":
    unittest.main()
