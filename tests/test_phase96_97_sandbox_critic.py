"""Engineering gates, including adversarial rejection and LM gradient isolation."""
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest
import torch

from nexus_expanse.safe_python_sandbox import SafePythonSandbox, VerificationLoopController
from nexus_expanse.value_critic import ValueCritic, best_of_n_select, pack_critic, restore_critic


def test_sandbox_valid_code_and_multibyte_output():
    result = SafePythonSandbox().run('x = sum(range(10))\nassert x == 45\nprint("é", x)')
    assert result.passed and result.output == 'é 45\n'.encode()


@pytest.mark.parametrize('source', [
    'import os', '__import__("os")', 'print((1).__class__)', 'open("/etc/passwd")',
    'eval("2+2")', 'exec("2+2")', 'print = len', 'def f(): pass',
    'print("é" * 1024)', 'assert False', 'x = [1] * 100000000',
])
def test_sandbox_fail_closed(source):
    result = SafePythonSandbox().run(source)
    assert not result.passed and len(result.output) <= 2048


def test_sandbox_timeout():
    start = time.monotonic()
    result = SafePythonSandbox(timeout=0.15).run('while True: pass')
    assert not result.passed and time.monotonic() - start < 2


@pytest.mark.parametrize('operation', [
    'os.open("/etc/passwd", os.O_RDONLY)',
    'os.fork()',
    'socket.socket()',
    'os.execv("/bin/true", ["true"])',
])
def test_kernel_denies_syscalls_even_without_ast(operation, tmp_path):
    # Install the real filter in a disposable child, then bypass the AST to
    # establish independent kernel enforcement of filesystem/process/network denial.
    worker = Path(__file__).resolve().parents[1] / 'nexus_expanse/safe_python_worker.py'
    script = tmp_path / 'probe.py'
    script.write_text('import importlib.util, os, socket\n'
                      f'spec = importlib.util.spec_from_file_location("worker", {str(worker)!r})\n'
                      'worker = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(worker)\n'
                      'worker.install_filter()\n' + operation + '\nos._exit(0)\n')
    result = subprocess.run([sys.executable, '-I', '-S', str(script)], capture_output=True, timeout=2)
    assert result.returncode < 0


def test_kernel_and_resource_limits(tmp_path):
    worker = Path(__file__).resolve().parents[1] / 'nexus_expanse/safe_python_worker.py'
    script = tmp_path / 'limits.py'
    script.write_text('import importlib.util, resource, sys\n'
                      f'spec = importlib.util.spec_from_file_location("worker", {str(worker)!r})\n'
                      'worker = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(worker)\n'
                      'original = worker.install_filter\n'
                      'def inspect():\n'
                      ' assert resource.getrlimit(resource.RLIMIT_AS) == (128*1024**2,)*2\n'
                      ' original()\n'
                      'worker.install_filter = inspect\nworker.main()\n')
    result = subprocess.run([sys.executable, '-I', '-S', str(script)], input=b'print(42)', capture_output=True, timeout=2)
    assert result.returncode == 0 and result.stdout == b'42\n'


def test_filter_installation_failure_is_closed(monkeypatch, tmp_path):
    worker = Path(__file__).resolve().parents[1] / 'nexus_expanse/safe_python_worker.py'
    script = tmp_path / 'failure.py'
    script.write_text('import importlib.util, ctypes\n'
                      f'spec = importlib.util.spec_from_file_location("worker", {str(worker)!r})\n'
                      'worker = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(worker)\n'
                      'def fail(*a, **k): raise OSError("no seccomp")\n'
                      'ctypes.CDLL = fail\nworker.main()\n')
    result = subprocess.run([sys.executable, '-I', '-S', str(script)], input=b'print("EXECUTED")', capture_output=True, timeout=2)
    assert result.returncode != 0 and b'EXECUTED' not in result.stdout


def test_verification_revisions_and_bound():
    controller = VerificationLoopController()
    result, history = controller.run(b'<check>assert False</check>', lambda _: b'<check>print(42)</check>')
    assert len(history) == 2 and history[-1].passed and result.endswith(b'<result>PASS:34320a</result>')
    _, failures = controller.run(b'<check>assert False</check>', lambda _: b'<check>assert False</check>')
    assert len(failures) == 3
    assert controller.run(b'plain bytes\xff', lambda _: pytest.fail())[1] == []


def test_critic_parameters_and_gradient_isolation():
    critic = ValueCritic()
    assert sum(p.numel() for p in critic.parameters()) == 131329
    assert 131329 / 122_000_000 <= 0.002
    base = torch.nn.Linear(5, 1024)
    original = {key: val.clone() for key, val in base.state_dict().items()}
    hidden = base(torch.randn(4, 5))
    logits = hidden.clone().detach()
    loss = critic.loss(hidden, torch.tensor([1., 0., 1., 0.]), pairs=torch.tensor([[0, 1], [2, 3]]))
    loss.backward()
    assert all(p.grad is None for p in base.parameters())
    assert all(p.grad is not None for p in critic.parameters())
    assert torch.equal(hidden.detach(), logits)
    assert all(torch.equal(original[key], val) for key, val in base.state_dict().items())


def test_temperature_and_batched_selection():
    critic = ValueCritic(16)
    x = torch.randn(8, 16, requires_grad=True)
    labels = torch.arange(8).remainder(2).float()
    before = torch.nn.functional.binary_cross_entropy_with_logits(critic(x), labels)
    critic.calibrate(x, labels)
    after = torch.nn.functional.binary_cross_entropy_with_logits(critic(x), labels)
    assert after <= before + 1e-7
    calls = []
    handle = critic.register_forward_hook(lambda *_: calls.append(1))
    candidate, index, scores = best_of_n_select(critic, x, list(range(8)))
    handle.remove()
    assert calls == [1] and candidate == index == int(scores.argmax()) and x.grad is None


def test_int8_repack_and_parent_binding():
    critic = ValueCritic(16)
    sha = 'a' * 64
    restored = restore_critic(pack_critic(critic, sha), sha)
    x = torch.randn(4, 16)
    repacked = restore_critic(pack_critic(restored, sha), sha)
    assert torch.equal(restored(x), repacked(x))
    assert pack_critic(restored, sha) == pack_critic(repacked, sha)
    with pytest.raises(ValueError, match='binding'):
        restore_critic(pack_critic(critic, sha), 'b' * 64)


def test_plain_cli_flag_off_and_snapshot_replay(tmp_path, capsys):
    from nexus_expanse.cli import default_model, main
    model = default_model()
    path = tmp_path / 'legacy.pt'
    path.write_bytes(model.snapshot(snapshot_quant='int8'))
    import json
    command = ['generate', '--snapshot', str(path), '--prompt-text', 'hello', '--max-bytes', '4']
    main(command)
    first = json.loads(capsys.readouterr().out)
    main(command + ['--best-of-n', '1', '--sandbox-max-rounds', '3'])
    second = json.loads(capsys.readouterr().out)
    for key in ('prefill_ms', 'ms_per_byte'):
        first.pop(key); second.pop(key)
    assert first == second


def test_critic_training_base_weights_and_firewall():
    from nexus_expanse.cli import default_model
    from nexus_expanse.value_critic import train_critic_only
    model = default_model()
    raw = model.snapshot()
    train = [(b'bright prose', True, 'prose'), (b'buggy code', False, 'code')]
    calibration = [(b'clear summary', True, 'instruction'), (b'bad answer', False, 'safety')]
    payload, report = train_critic_only(model, raw, train, calibration, steps=2)
    assert report['base_weight_max_diff'] == 0.0 and report['added_kv_bytes'] == 0
    assert report['donor_forward_calls'] == 0
    assert restore_critic(payload, __import__('hashlib').sha256(raw).hexdigest())
    with pytest.raises(ValueError, match='math'):
        train_critic_only(model, raw, [(b'a', True, 'math'), (b'b', False, 'math')], calibration)
    with pytest.raises(ValueError, match='overlap'):
        train_critic_only(model, raw, train, train)
