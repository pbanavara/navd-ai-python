class AppendLog:
    """Append-only log file storing conversation turns as JSONL."""

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path
        # Open in append+read binary mode
        self._file = open(file_path, "a+b")
        # Track current end-of-file offset
        self._file.seek(0, 2)
        self._current_offset = self._file.tell()

    def append(self, line: str) -> tuple[int, int]:
        """Append a JSON line (with trailing newline). Returns (offset, length)."""
        data = (line + "\n").encode("utf-8")
        offset = self._current_offset
        self._file.write(data)
        self._file.flush()
        length = len(data)
        self._current_offset += length
        return offset, length

    def read(self, offset: int, length: int) -> str:
        """Read a slice of the log by byte position."""
        self._file.seek(offset)
        return self._file.read(length).decode("utf-8")

    @property
    def position(self) -> int:
        return self._current_offset

    def close(self) -> None:
        self._file.close()
