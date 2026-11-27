"""C++ Compiler Subsystem for AISwarm."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from aiswarm.security.sandbox import ExecutionSandbox
from aiswarm.utils.compat_log import get_logger

logger = get_logger(__name__)


class CppCompiler:
    """C++ Compiler and Test Execution Engine."""

    def __init__(self, sandbox: ExecutionSandbox | None = None) -> None:
        self.sandbox = sandbox or ExecutionSandbox()
        self.compiler_path = self._detect_compiler()

    def _detect_compiler(self) -> str:
        """Detect available C++ compiler (g++, clang++, or cl.exe)."""
        for comp in ["g++", "clang++", "cl"]:
            if shutil.which(comp):
                logger.info("cpp_compiler.detected", compiler=comp)
                return comp
        return "g++"

    def stage_code(self, files: dict[str, str]) -> list[Path]:
        """Write source code files into the sandbox workspace directory."""
        staged_paths: list[Path] = []
        for rel_path, content in files.items():
            p = Path(rel_path)
            dest = p if p.is_absolute() else (self.sandbox.workspace_dir / p)
            dest = dest.resolve()
            self.sandbox.validate_path_in_workspace(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content or "", encoding="utf-8")
            staged_paths.append(dest)
        return staged_paths

    async def compile(
        self,
        source_files: list[str],
        output_binary: str = "main.exe",
        std_version: str = "c++17",
        extra_flags: list[str] | None = None,
        stage_files: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Compile C++ source files into an executable binary using sandbox."""
        if stage_files:
            self.stage_code(stage_files)
        if self.compiler_path == "cl":
            # Translate standard to MSVC syntax, e.g. c++17 -> /std:c++17
            std_flag = f"/std:{std_version}"
            cmd = [self.compiler_path, "/EHsc", std_flag] + source_files + [f"/Fe:{output_binary}"]
        else:
            cmd = [self.compiler_path, f"-std={std_version}"] + source_files + ["-o", output_binary]

        if extra_flags:
            cmd.extend(extra_flags)

        logger.info("cpp_compiler.compiling", command=cmd)
        result = await self.sandbox.execute_sandboxed_command(cmd)
        return {
            "success": result.get("returncode") == 0,
            "compiler": self.compiler_path,
            "output_binary": output_binary,
            "stdout": result.get("stdout", ""),
            "stderr": result.get("stderr", ""),
            "returncode": result.get("returncode", -1),
        }

    async def run_tests(self, test_binary: str = "main.exe") -> dict[str, Any]:
        """Execute compiled C++ test binary in sandbox."""
        import sys

        # On Windows use just the binary name; on Unix prefix with ./
        if sys.platform == "win32":
            binary_cmd = [test_binary]
        else:
            binary_cmd = [f"./{test_binary}"]
        result = await self.sandbox.execute_sandboxed_command(binary_cmd)
        return {
            "passed": result.get("returncode") == 0,
            "stdout": result.get("stdout", ""),
            "stderr": result.get("stderr", ""),
            "returncode": result.get("returncode", -1),
        }
