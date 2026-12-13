"""Tests for StaleFileGuard shared by the read, edit, and write vended tools."""

import asyncio
import sys
from types import SimpleNamespace

import pytest

from strands.sandbox.not_a_sandbox_local_environment import NotASandboxLocalEnvironment
from strands.types.tools import ToolContext
from strands.vended_tools import StaleFileGuard, make_edit, make_read, make_write
from strands.vended_tools._stale_file_guard import _key


class _SlowReadSandbox(NotASandboxLocalEnvironment):
    """Yields after each read so parallel calls interleave between read and write."""

    async def read_file(self, path, **kwargs):
        data = await super().read_file(path, **kwargs)
        await asyncio.sleep(0.01)
        return data


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX path semantics assumed")


@pytest.fixture
def ctx():
    return ToolContext(
        tool_use={"name": "read", "toolUseId": "test-id", "input": {}},
        agent=SimpleNamespace(sandbox=NotASandboxLocalEnvironment()),
        invocation_state={},
    )


@pytest.fixture
def guard():
    return StaleFileGuard()


@pytest.fixture
def tools(guard):
    sandbox = NotASandboxLocalEnvironment()
    return SimpleNamespace(
        read=make_read(sandbox=sandbox, stale_file_guard=guard),
        edit=make_edit(sandbox=sandbox, stale_file_guard=guard),
        write=make_write(sandbox=sandbox, stale_file_guard=guard),
    )


@pytest.fixture
def file(tmp_path):
    path = tmp_path / "app.py"
    path.write_text("a = 1\nb = 2\n")
    return path


class TestEdit:
    @pytest.mark.asyncio
    async def test_edit_after_read_succeeds(self, tools, ctx, file):
        await tools.read(path=str(file), tool_context=ctx)
        await tools.edit(path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx)
        assert file.read_text() == "a = 10\nb = 2\n"

    @pytest.mark.asyncio
    async def test_edit_without_read_is_refused(self, tools, ctx, file):
        with pytest.raises(ValueError, match="has not been read yet. Read it before editing it"):
            await tools.edit(path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx)
        assert file.read_text() == "a = 1\nb = 2\n"

    @pytest.mark.asyncio
    async def test_edit_after_outside_change_is_refused(self, tools, ctx, file):
        await tools.read(path=str(file), tool_context=ctx)
        file.write_text("a = 1\nb = 2\nc = 3\n")
        with pytest.raises(ValueError, match="changed since it was last read. Read it again before editing it"):
            await tools.edit(path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx)
        assert file.read_text() == "a = 1\nb = 2\nc = 3\n"

    @pytest.mark.asyncio
    async def test_reading_again_allows_the_edit(self, tools, ctx, file):
        await tools.read(path=str(file), tool_context=ctx)
        file.write_text("a = 1\nb = 2\nc = 3\n")
        await tools.read(path=str(file), tool_context=ctx)
        await tools.edit(path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx)
        assert file.read_text() == "a = 10\nb = 2\nc = 3\n"

    @pytest.mark.asyncio
    async def test_consecutive_edits_need_no_read_in_between(self, tools, ctx, file):
        await tools.read(path=str(file), tool_context=ctx)
        await tools.edit(path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx)
        await tools.edit(path=str(file), old_str="b = 2", new_str="b = 20", tool_context=ctx)
        assert file.read_text() == "a = 10\nb = 20\n"

    @pytest.mark.asyncio
    async def test_partial_read_counts_as_read(self, tools, ctx, file):
        await tools.read(path=str(file), offset=2, limit=1, tool_context=ctx)
        await tools.edit(path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx)
        assert file.read_text() == "a = 10\nb = 2\n"

    @pytest.mark.asyncio
    async def test_read_of_empty_file_counts_as_read(self, tools, ctx, tmp_path):
        path = tmp_path / "empty.txt"
        path.write_text("")
        await tools.read(path=str(path), tool_context=ctx)
        await tools.write(path=str(path), content="x\n", tool_context=ctx)
        assert path.read_text() == "x\n"

    @pytest.mark.asyncio
    async def test_path_spelling_does_not_matter(self, tools, ctx, file):
        await tools.read(path=str(file), tool_context=ctx)
        await tools.edit(
            path=str(file.parent) + "//./" + file.name, old_str="a = 1", new_str="a = 10", tool_context=ctx
        )
        assert file.read_text() == "a = 10\nb = 2\n"

    @pytest.mark.asyncio
    async def test_read_refused_for_size_counts_as_read(self, guard, ctx, file):
        sandbox = NotASandboxLocalEnvironment()
        with pytest.raises(ValueError, match="exceeding"):
            await make_read(sandbox=sandbox, stale_file_guard=guard, max_bytes=3)(path=str(file), tool_context=ctx)
        await make_edit(sandbox=sandbox, stale_file_guard=guard)(
            path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx
        )
        assert file.read_text() == "a = 10\nb = 2\n"

    @pytest.mark.asyncio
    async def test_read_past_the_end_counts_as_read(self, tools, ctx, file):
        await tools.read(path=str(file), offset=50, tool_context=ctx)
        await tools.edit(path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx)
        assert file.read_text() == "a = 10\nb = 2\n"

    @pytest.mark.asyncio
    async def test_crlf_file_can_be_edited_twice(self, tools, ctx, file):
        file.write_bytes(b"a = 1\r\nb = 2\r\n")
        await tools.read(path=str(file), tool_context=ctx)
        await tools.edit(path=str(file), old_str="a = 1\nb = 2", new_str="a = 10\nb = 20", tool_context=ctx)
        await tools.edit(path=str(file), old_str="b = 20", new_str="b = 200", tool_context=ctx)
        assert file.read_bytes() == b"a = 10\r\nb = 200\r\n"

    @pytest.mark.asyncio
    async def test_removing_a_byte_order_mark_counts_as_a_change(self, tools, ctx, file):
        file.write_bytes(b"\xef\xbb\xbfa = 1\n")
        await tools.read(path=str(file), tool_context=ctx)
        file.write_bytes(b"a = 1\n")
        with pytest.raises(ValueError, match="changed since it was last read"):
            await tools.edit(path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx)

    @pytest.mark.asyncio
    async def test_parallel_edits_to_one_file_both_land(self, guard, ctx, file):
        sandbox = _SlowReadSandbox()
        edit_tool = make_edit(sandbox=sandbox, stale_file_guard=guard)
        await make_read(sandbox=sandbox, stale_file_guard=guard)(path=str(file), tool_context=ctx)
        await asyncio.gather(
            edit_tool(path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx),
            edit_tool(path=str(file), old_str="b = 2", new_str="b = 20", tool_context=ctx),
        )
        assert file.read_text() == "a = 10\nb = 20\n"


class TestWrite:
    @pytest.mark.asyncio
    async def test_creating_a_new_file_needs_no_read(self, tools, ctx, tmp_path):
        path = tmp_path / "new" / "file.txt"
        await tools.write(path=str(path), content="hello\n", tool_context=ctx)
        assert path.read_text() == "hello\n"

    @pytest.mark.asyncio
    async def test_overwrite_without_read_is_refused(self, tools, ctx, file):
        with pytest.raises(ValueError, match="has not been read yet. Read it before writing to it"):
            await tools.write(path=str(file), content="x\n", tool_context=ctx)
        assert file.read_text() == "a = 1\nb = 2\n"

    @pytest.mark.asyncio
    async def test_overwrite_after_outside_change_is_refused(self, tools, ctx, file):
        await tools.read(path=str(file), tool_context=ctx)
        file.write_text("changed\n")
        with pytest.raises(ValueError, match="changed since it was last read"):
            await tools.write(path=str(file), content="x\n", tool_context=ctx)
        assert file.read_text() == "changed\n"

    @pytest.mark.asyncio
    async def test_overwrite_after_read_succeeds(self, tools, ctx, file):
        await tools.read(path=str(file), tool_context=ctx)
        await tools.write(path=str(file), content="x\n", tool_context=ctx)
        assert file.read_text() == "x\n"

    @pytest.mark.asyncio
    async def test_edit_after_own_write_succeeds(self, tools, ctx, tmp_path):
        path = tmp_path / "file.txt"
        await tools.write(path=str(path), content="a = 1\n", tool_context=ctx)
        await tools.edit(path=str(path), old_str="a = 1", new_str="a = 2", tool_context=ctx)
        assert path.read_text() == "a = 2\n"

    @pytest.mark.asyncio
    async def test_overwriting_an_unread_binary_file_is_refused(self, tools, ctx, tmp_path):
        path = tmp_path / "blob.bin"
        path.write_bytes(b"\xff\xfe\x00")
        with pytest.raises(ValueError, match="has not been read yet"):
            await tools.write(path=str(path), content="text\n", tool_context=ctx)
        assert path.read_bytes() == b"\xff\xfe\x00"

    @pytest.mark.asyncio
    async def test_overwriting_an_image_after_reading_it_succeeds(self, tools, ctx, tmp_path):
        path = tmp_path / "pic.png"
        path.write_bytes(PNG)
        await tools.read(path=str(path), tool_context=ctx)
        await tools.write(path=str(path), content="text\n", tool_context=ctx)
        assert path.read_text() == "text\n"

    @pytest.mark.asyncio
    async def test_overwriting_an_image_changed_after_reading_it_is_refused(self, tools, ctx, tmp_path):
        path = tmp_path / "pic.png"
        path.write_bytes(PNG)
        await tools.read(path=str(path), tool_context=ctx)
        path.write_bytes(PNG + b"\x01")
        with pytest.raises(ValueError, match="changed since it was last read"):
            await tools.write(path=str(path), content="text\n", tool_context=ctx)

    @pytest.mark.asyncio
    async def test_file_that_became_binary_after_read_is_refused(self, tools, ctx, file):
        await tools.read(path=str(file), tool_context=ctx)
        file.write_bytes(b"\xff\xfe\x00")
        with pytest.raises(ValueError, match="changed since it was last read"):
            await tools.write(path=str(file), content="x\n", tool_context=ctx)

    @pytest.mark.asyncio
    async def test_recreating_a_deleted_file_is_allowed(self, tools, ctx, file):
        await tools.read(path=str(file), tool_context=ctx)
        file.unlink()
        await tools.write(path=str(file), content="x\n", tool_context=ctx)
        assert file.read_text() == "x\n"


class TestRequireReadOff:
    @pytest.mark.asyncio
    async def test_write_after_outside_change_is_still_refused(self, ctx, file):
        guard = StaleFileGuard(require_read=False)
        sandbox = NotASandboxLocalEnvironment()
        await make_read(sandbox=sandbox, stale_file_guard=guard)(path=str(file), tool_context=ctx)
        file.write_text("changed\n")
        with pytest.raises(ValueError, match="changed since it was last read"):
            await make_write(sandbox=sandbox, stale_file_guard=guard)(path=str(file), content="x\n", tool_context=ctx)
        assert file.read_text() == "changed\n"

    @pytest.mark.asyncio
    async def test_unread_file_can_be_edited_and_overwritten(self, ctx, file):
        guard = StaleFileGuard(require_read=False)
        sandbox = NotASandboxLocalEnvironment()
        await make_edit(sandbox=sandbox, stale_file_guard=guard)(
            path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx
        )
        await make_write(sandbox=sandbox, stale_file_guard=guard)(path=str(file), content="x\n", tool_context=ctx)
        assert file.read_text() == "x\n"

    @pytest.mark.asyncio
    async def test_change_after_read_is_still_refused(self, ctx, file):
        guard = StaleFileGuard(require_read=False)
        sandbox = NotASandboxLocalEnvironment()
        await make_read(sandbox=sandbox, stale_file_guard=guard)(path=str(file), tool_context=ctx)
        file.write_text("changed\n")
        with pytest.raises(ValueError, match="changed since it was last read"):
            await make_edit(sandbox=sandbox, stale_file_guard=guard)(
                path=str(file), old_str="changed", new_str="x", tool_context=ctx
            )


class TestWithoutGuard:
    @pytest.mark.asyncio
    async def test_tools_without_a_guard_do_not_check(self, ctx, file):
        sandbox = NotASandboxLocalEnvironment()
        await make_edit(sandbox=sandbox)(path=str(file), old_str="a = 1", new_str="a = 10", tool_context=ctx)
        await make_write(sandbox=sandbox)(path=str(file), content="x\n", tool_context=ctx)
        assert file.read_text() == "x\n"


class TestGuard:
    def test_require_read_is_read_only(self):
        guard = StaleFileGuard(require_read=False)
        assert guard.require_read is False
        with pytest.raises(AttributeError):
            guard.require_read = True  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("/a/b", "/a/b"),
            ("/a//b/", "/a/b"),
            ("/a/./b", "/a/b"),
            ("C:\\x\\.\\y", "C:/x/y"),
            ("C:/x//y", "C:/x/y"),
        ],
    )
    def test_key_spells_a_path_one_way(self, path, expected):
        assert _key(path) == expected
