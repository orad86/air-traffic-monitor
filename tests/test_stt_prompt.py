"""The speech-to-text prompt may change only after an `eval` on labelled clips (weak audio makes the model echo it).
Refactors must leave it byte for byte the same: these fingerprints catch any change."""

import hashlib

from air_traffic_monitor import evaluate, transcribe


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_stt_prompts_are_unchanged():
    assert fingerprint(transcribe.build_prompt()) == "dad51fc0f9c1cd3bd4497d31b8282768aa155e84a921f48d990f5cc39d5a0413"
    assert (
        fingerprint(transcribe.build_prompt(["CWK", "CSN"]))
        == "e8b4aa736a09519ebdf3d1078e4c38f1b557aad51067251567c6ffb7492d91eb"
    )
    assert fingerprint(evaluate.GPT_TRANSCRIBE_CONTEXT) == (
        "99167deb398bb0d69ff8710ee506dbe527e805294b9afc7f5c53f587b9607649"
    )
    assert fingerprint(", ".join(evaluate.GPT_TRANSCRIBE_KEYWORDS)) == (
        "60ca60cdd22c3c57ec569acb8b562599ab0ad8dc35199883ded9859fb582ae2f"
    )
