"""Process-local SCC fixes; never modifies the shared environment or recipe."""
import multiprocessing as mp
import multiprocessing.connection as connection
import os
import sys
import uuid

_original_address = connection.arbitrary_address


class ManagedLoader:
    """Keep the raw DataLoader iterator so prefetched tensors can finish on exit."""
    def __init__(self, loader):
        self.loader = loader
        self.iterator = None

    def __iter__(self):
        self.iterator = iter(self.loader)
        return self.iterator

    def close(self):
        iterator = self.iterator
        if iterator is None or not hasattr(iterator, "_shutdown_workers"):
            return
        if not iterator._shutdown:
            # PyTorch 2.3: finish outstanding transfers without enqueueing more.
            # This runs only after training/evaluation/checkpoint work is done.
            iterator._try_put_index = lambda: None
            try:
                while iterator._rcvd_idx < iterator._send_idx:
                    next(iterator)
            finally:
                iterator._shutdown_workers()
        for worker in iterator._workers:
            worker.join(timeout=5)
        exits = [worker.exitcode for worker in iterator._workers]
        if any(code != 0 for code in exits):
            raise RuntimeError(f"DataLoader workers did not shut down cleanly: {exits}")
        print(f"DataLoader drained; worker exit codes: {exits}", flush=True)


def socket_address(family):
    # Python supports Linux abstract sockets. No pathname, NFS file, or unlink.
    if family == "AF_UNIX" and sys.platform == "linux":
        return f"\0cafuser_{os.getuid()}_{os.getpid()}_{uuid.uuid4().hex}"
    return _original_address(family)


def install_socket_fix():
    connection.arbitrary_address = socket_address


def bounded_pq(matched_annotations, gt_folder, pred_folder, categories):
    import numpy as np
    from panopticapi.evaluation import PQStat, pq_compute_single_core

    slots = int(os.environ.get("NSLOTS", "1"))
    workers = max(1, min(slots, len(matched_annotations)))
    chunks = np.array_split(matched_annotations, workers)
    # Spawn safely from a process that has initialized CUDA.
    pool = mp.get_context("spawn").Pool(workers)
    try:
        jobs = [pool.apply_async(pq_compute_single_core,
                (i, chunk, gt_folder, pred_folder, categories))
                for i, chunk in enumerate(chunks)]
        result = PQStat()
        for job in jobs:
            result += job.get()
        pool.close()
    except BaseException:
        pool.terminate()
        raise
    finally:
        pool.join()
    return result


def install_pq_fix():
    import panopticapi.evaluation as evaluation
    evaluation.pq_compute_multi_core = bounded_pq


# Reexecuted by spawn children, before any multiprocessing socket is created.
install_socket_fix()
