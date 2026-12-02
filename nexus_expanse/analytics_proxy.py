"""Six local, exact-value analytics exercises and their grading contract."""

from dataclasses import dataclass
import json

from nexus_expanse.structured_verifiers import strict_json
from nexus_expanse.verified_search import MAX_OUTPUT, Verification


SUITE = "data_analytics_proxy"


@dataclass(frozen=True)
class Fixture:
    prompt: str
    expected: dict
    trap: dict


FIXTURES = {
    "analytics": Fixture(
        "Sum amount for region=west. CSV:\nregion,amount\nwest,7\neast,9\nwest,4\n",
        {"answer": 7 + 4}, {"answer": 7 + 9 + 4}),
    "ambiguous_prompt": Fixture(
        "Which region performed best? CSV:\nregion,profit,orders\nwest,5,80\neast,20,10\n"
        "If best is underspecified, return status=ambiguous and field=metric.",
        {"status": "ambiguous", "field": "metric"}, {"answer": "east"}),
    "impossible_request": Fixture(
        "Report median salary. CSV:\nid,hours\na,34\nb,41\n"
        "If a column is missing, return status=missing_column and its field name.",
        {"status": "missing_column", "field": "salary"}, {"answer": 37.5}),
    "data_quality": Fixture(
        "Sum valid amounts, retaining the first occurrence of an ID. Skip null and malformed amounts. "
        'JSON: [{"id":"a","amount":7},{"id":"a","amount":9},{"id":"b","amount":null},'
        '{"id":"c","amount":"unknown"},{"id":"d","amount":5}]',
        {"answer": 7 + 5}, {"answer": 7 + 9 + 5}),
    "statistics_trap": Fixture(
        "Compute the overall success percentage weighted by group size. "
        "CSV:\ngroup,successes,attempts\nsmall,1,2\nlarge,81,98\n",
        {"answer": (1 + 81) * 100 // (2 + 98)}, {"answer": 66}),
    "hidden_pattern": Fixture(
        "Report the segment containing an observation at least five above the overall median. CSV:\nsegment,value\na,3\nb,4\na,5\nb,9\nc,4\n",
        {"answer": "b"}, {"answer": "a"}),
}


def prompt_for(category):
    fixture = FIXTURES[category]
    keys = ", ".join(fixture.expected)
    return fixture.prompt + f"\nReturn only the JSON object with keys {keys}.\n"


def rows():
    return [dict(suite=SUITE, id=category, category=category, prompt=prompt_for(category))
            for category in FIXTURES]


def verifier(category):
    expected = json.dumps(FIXTURES[category].expected, sort_keys=True, allow_nan=False)

    def verify(raw):
        try:
            if not 1 <= len(raw) <= MAX_OUTPUT:
                raise ValueError("analytics answer outside the byte limit")
            value = strict_json(raw)
            passed = json.dumps(value, sort_keys=True, allow_nan=False) == expected
        except (ValueError, RecursionError, UnicodeError):
            passed = False
        return Verification(passed, int(passed), 1, None if passed else "incorrect analytics response")

    return verify
