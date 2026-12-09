"""The old import paths the running task loop still uses."""

from touchstone.cli import generate as cli
from touchstone.fence import fence
from touchstone.gate import gate
from touchstone.generate import generator as gen


def test_old_generator_path_reexports_the_stage_functions():
    assert gen.gate is gate
    assert gen.fence is fence
    for name in gen.__all__:
        assert getattr(gen, name) is not None


def test_cli_module_keeps_the_helpers_scripts_call():
    assert callable(cli.run_async)
    assert callable(cli._report)
