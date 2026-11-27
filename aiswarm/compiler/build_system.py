"""Build system router."""

from __future__ import annotations

from aiswarm.schemas.task import Task, CompilerOutput


class BuildSystem:
    """Routes compilation tasks to the appropriate language compiler."""

    async def compile(self, task: Task) -> CompilerOutput:
        language = task.target_language.lower()
        if language in ("python", "py"):
            from aiswarm.compiler.python import PythonCompiler

            return await PythonCompiler().compile(task)
        if language in ("cpp", "c++", "c"):
            from aiswarm.compiler.cpp import CppCompiler

            comp = CppCompiler()
            target_files = task.target_files or ["main.cpp"]

            # Resolve generated files mapping to stage into sandbox workspace
            stage_files: dict[str, str] = {}
            if task.generated_files and isinstance(task.generated_files, dict):
                stage_files.update(task.generated_files)
            elif task.metadata and isinstance(task.metadata.get("generated_files"), dict):
                stage_files.update(task.metadata["generated_files"])
            elif hasattr(task, "get_file_map"):
                stage_files.update(task.get_file_map())

            if not stage_files and task.generated_code:
                primary_file = target_files[0] if target_files else "main.cpp"
                stage_files[primary_file] = task.generated_code

            # Ensure primary target_file has content if generated_code is provided
            if task.generated_code and target_files and target_files[0] not in stage_files:
                stage_files[target_files[0]] = task.generated_code

            if stage_files:
                comp.stage_code(stage_files)

            res = await comp.compile(source_files=target_files)
            output = CompilerOutput(
                success=res.get("success", False),
                stdout=res.get("stdout", ""),
                stderr=res.get("stderr", ""),
                exit_code=res.get("returncode", -1),
                command=f"cpp_compile:{res.get('compiler', 'g++')}",
            )
            task.compiler_output = output
            return output
        if language in ("rust", "rs"):
            from aiswarm.compiler.rust import RustCompiler

            return await RustCompiler().compile(task)

        # Fail closed for unsupported languages
        output = CompilerOutput(
            success=False,
            stdout="",
            stderr=f"No compiler configured for unsupported language: {language}",
            exit_code=1,
            command=f"unsupported:{language}",
        )
        task.compiler_output = output
        return output
