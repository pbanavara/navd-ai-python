import io
import os

import numpy as np
import pyarrow as pa


class EmbeddingIndex:
    """
    Manages an Apache Arrow IPC stream file storing embedding vectors with
    their source byte ranges in the conversation log.

    Append strategy: new batches are appended by stripping the schema prefix
    from the serialized stream and truncating the old EOS marker (8 bytes),
    avoiding a full rewrite on every flush.
    """

    _EOS_SIZE = 8  # Arrow IPC EOS marker: 4 bytes 0xFFFFFFFF + 4 bytes 0x00000000

    def __init__(self, file_path: str, dim: int) -> None:
        self.file_path = file_path
        self.dim = dim
        self.schema = pa.schema(
            [
                pa.field("vector", pa.list_(pa.float32(), dim)),
                pa.field("norm", pa.float64()),
                pa.field("offset", pa.int64()),
                pa.field("length", pa.int64()),
            ]
        )
        self._schema_size = self._compute_schema_size()
        self._pending: list[tuple[np.ndarray, float, int, int]] = []

    def _compute_schema_size(self) -> int:
        """Size of the schema message in an IPC stream (excluding EOS)."""
        sink = io.BytesIO()
        writer = pa.ipc.new_stream(sink, self.schema)
        writer.close()
        return sink.tell() - self._EOS_SIZE

    def _make_batch(
        self, entries: list[tuple[np.ndarray, float, int, int]]
    ) -> pa.RecordBatch:
        vectors = np.array([e[0] for e in entries], dtype=np.float32)
        flat = pa.array(vectors.flatten().tolist(), type=pa.float32())
        vector_col = pa.FixedSizeListArray.from_arrays(
            flat, type=pa.list_(pa.float32(), self.dim)
        )
        return pa.record_batch(
            {
                "vector": vector_col,
                "norm": pa.array([e[1] for e in entries], type=pa.float64()),
                "offset": pa.array([e[2] for e in entries], type=pa.int64()),
                "length": pa.array([e[3] for e in entries], type=pa.int64()),
            },
            schema=self.schema,
        )

    def append(self, entries: list[dict]) -> None:
        """Buffer entries in memory (call flush() to persist)."""
        for entry in entries:
            vec = np.asarray(entry["vector"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            self._pending.append((vec, norm, entry["offset"], entry["length"]))

    def flush(self) -> None:
        """Write pending entries to disk using the smart-append strategy."""
        if not self._pending:
            return

        batch = self._make_batch(self._pending)

        sink = io.BytesIO()
        writer = pa.ipc.new_stream(sink, self.schema)
        writer.write_batch(batch)
        writer.close()
        full_bytes = sink.getvalue()

        # Bytes after the schema (batch payload + EOS)
        batch_and_eos = full_bytes[self._schema_size :]

        if not os.path.exists(self.file_path):
            with open(self.file_path, "wb") as f:
                f.write(full_bytes)
        else:
            current_size = os.path.getsize(self.file_path)
            with open(self.file_path, "r+b") as f:
                # Truncate old EOS, then append new batch + EOS
                f.truncate(current_size - self._EOS_SIZE)
                f.seek(0, 2)
                f.write(batch_and_eos)

        self._pending = []

    def read_all(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (vectors[n,d], norms[n], offsets[n], lengths[n])."""
        all_vectors: list[list[float]] = []
        all_norms: list[float] = []
        all_offsets: list[int] = []
        all_lengths: list[int] = []

        if os.path.exists(self.file_path):
            with open(self.file_path, "rb") as f:
                reader = pa.ipc.open_stream(f)
                for batch in reader:
                    d = batch.to_pydict()
                    all_vectors.extend(d["vector"])
                    all_norms.extend(d["norm"])
                    all_offsets.extend(d["offset"])
                    all_lengths.extend(d["length"])

        for vec, norm, offset, length in self._pending:
            all_vectors.append(vec.tolist())
            all_norms.append(norm)
            all_offsets.append(offset)
            all_lengths.append(length)

        if not all_vectors:
            return (
                np.empty((0, self.dim), dtype=np.float32),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )

        return (
            np.array(all_vectors, dtype=np.float32),
            np.array(all_norms, dtype=np.float64),
            np.array(all_offsets, dtype=np.int64),
            np.array(all_lengths, dtype=np.int64),
        )

    def last_indexed_end(self) -> int:
        """Byte offset in the log immediately after the last indexed chunk."""
        _, _, offsets, lengths = self.read_all()
        if len(offsets) == 0:
            return 0
        return int(offsets[-1] + lengths[-1])

    def close(self) -> None:
        self.flush()
