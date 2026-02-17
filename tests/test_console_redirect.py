"""Тесты редиректа stdout/stderr и удаления ANSI-последовательностей."""
import pytest

from app.console_redirect import strip_ansi


class TestStripAnsi:
    """Удаление ANSI escape-последовательностей из строки."""

    def test_empty_string(self) -> None:
        assert strip_ansi("") == ""

    def test_plain_text_unchanged(self) -> None:
        assert strip_ansi("hello") == "hello"
        assert strip_ansi("Epoch 1/50") == "Epoch 1/50"

    def test_strips_escape_sequences(self) -> None:
        # типичные последовательности: цвет, сброс, erase to end of line
        assert strip_ansi("foo\x1b[0m bar") == "foo bar"
        assert strip_ansi("\x1b[31mred\x1b[0m") == "red"
        assert strip_ansi("line\x1b[K") == "line"

    def test_strips_complex_sequence(self) -> None:
        s = "\x1b[1;32mbold green\x1b[0m"
        assert strip_ansi(s) == "bold green"
