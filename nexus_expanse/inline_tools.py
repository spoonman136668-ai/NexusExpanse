"""Reference-blind bounded tools driven only by emitted candidate bytes."""

import textwrap


class InlineTools:
    def __init__(self, limit, *, data_firewall=False):
        self.limit = limit
        self.calls = 0
        self.errors = 0
        self.consumed = 0
        self.data_firewall = data_firewall
        self.data_seen = False
        self.firewall_events = []

    def prepare(self, prompt):
        from nexus_expanse.data_firewall import CLOSE, OPEN, span_events

        self.data_seen = OPEN in prompt or CLOSE in prompt
        self.firewall_events.extend(span_events(prompt, "inline_prompt"))

    def finish(self, raw):
        if self.data_firewall:
            from nexus_expanse.data_firewall import span_events

            self.firewall_events.extend(span_events(raw, "inline_candidate"))

    def in_block(self, raw):
        return any(raw.rfind(b"<" + tag + b">") > raw.rfind(b"</" + tag + b">")
                   for tag in (b"calc", b"py"))

    def trigger(self, raw, remaining):
        if self.calls >= self.limit:
            return b""
        if self.data_firewall and not self.data_seen:
            from nexus_expanse.data_firewall import CLOSE, OPEN

            self.data_seen = OPEN in raw or CLOSE in raw
        for tag in (b"calc", b"py"):
            closing = b"</" + tag + b">"
            if not raw.endswith(closing):
                continue
            start = raw.rfind(b"<" + tag + b">", self.consumed)
            if start < 0:
                continue
            self.consumed = len(raw)
            if self.data_firewall:
                from nexus_expanse.data_firewall import events

                if self.data_seen:
                    self.firewall_events.extend(events(raw[start:], "inline_candidate"))
                    self.firewall_events.append(dict(source="inline_candidate", kind="untrusted_tool_blocked"))
                    return b""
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
                if len(encoded) > 64 or not self.data_firewall and (b"<" in encoded or b">" in encoded):
                    raise ValueError("invalid inline result")
                if self.data_firewall:
                    from nexus_expanse.data_firewall import events, frame

                    self.firewall_events.extend(events(encoded, "inline_output"))
                    encoded = frame(encoded)
                output = b"<out>" + encoded + b"</out>"
                if len(output) > remaining:
                    raise ValueError("result exceeds remaining decode budget")
                if self.data_firewall:
                    self.data_seen = True
            except (ArithmeticError, UnicodeError, ValueError, TypeError, RecursionError):
                self.errors += 1
                output = b"<out>ERROR</out>"
            return output
        return b""
