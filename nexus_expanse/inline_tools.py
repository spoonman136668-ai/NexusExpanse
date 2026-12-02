"""Reference-blind bounded tools driven only by emitted candidate bytes."""

import textwrap


class InlineTools:
    def __init__(self, limit):
        self.limit = limit
        self.calls = 0
        self.errors = 0
        self.consumed = 0

    def in_block(self, raw):
        return any(raw.rfind(b"<" + tag + b">") > raw.rfind(b"</" + tag + b">")
                   for tag in (b"calc", b"py"))

    def trigger(self, raw, remaining):
        if self.calls >= self.limit:
            return b""
        for tag in (b"calc", b"py"):
            closing = b"</" + tag + b">"
            if not raw.endswith(closing):
                continue
            start = raw.rfind(b"<" + tag + b">", self.consumed)
            if start < 0:
                continue
            self.consumed = len(raw)
            # Require room for a complete error frame before executing anything.
            if remaining < len(b"<out>ERROR</out>"):
                return b""
            self.calls += 1
            try:
                source = raw[start + len(tag) + 2:-len(closing)].decode("utf-8")
                if tag == b"calc":
                    from nexus_expanse.verified_search import _parse, _validate, _evaluate

                    expression = _parse(source.strip(), "eval").body
                    _validate(expression, (), True)
                    result = str(_evaluate(expression, {}))
                else:
                    from nexus_expanse.python_fn_sandbox import run_function

                    program = "def inline_value():\n" + textwrap.indent(textwrap.dedent(source).strip(), "    ")
                    result, error = run_function(program, program, ("inline_value", ()), [],
                                                 require_valid_syntax=True, inline=True)
                    if error is not None:
                        raise ValueError(error)
                encoded = result.encode("utf-8")
                if len(encoded) > 64 or b"<" in encoded or b">" in encoded:
                    raise ValueError("invalid inline result")
                output = b"<out>" + encoded + b"</out>"
                if len(output) > remaining:
                    raise ValueError("result exceeds remaining decode budget")
            except (ArithmeticError, UnicodeError, ValueError, TypeError, RecursionError):
                self.errors += 1
                output = b"<out>ERROR</out>"
            return output
        return b""
