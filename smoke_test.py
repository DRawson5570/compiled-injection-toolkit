"""Smoke test: verify the package imports and cartridge building works."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    from compiled_injection.engine.injector import AttentionInject, StepwiseMLP
    from compiled_injection.engine.mentoring_harness import (
        MentoringHarness, _build_contrastive_vectors, _calibrate_per_token_alphas,
    )
    assert AttentionInject is not None
    assert MentoringHarness is not None
    assert _build_contrastive_vectors is not None
    return True

def test_demo_config():
    from demo_server import CARTRIDGES, PORT
    assert len(CARTRIDGES) >= 6, f"Expected >=6 cartridges, got {len(CARTRIDGES)}"
    for name, cfg in CARTRIDGES.items():
        assert "trigger" in cfg, f"{name} missing trigger"
        assert "target" in cfg, f"{name} missing target"
        assert "layer" in cfg, f"{name} missing layer"
        assert 1 <= cfg["max_steps"] <= 20, f"{name} max_steps out of range"
    return True

if __name__ == "__main__":
    assert test_imports(), "Import test failed"
    assert test_demo_config(), "Demo config test failed"
    print("All smoke tests passed ✓")
