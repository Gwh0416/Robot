import os
import zipfile
import shutil
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

# ====== 配置区 ======
TRAINING_DIR = r"D:\CALVIN-data\task_ABC_D\training"
ANN_PATH     = os.path.join(TRAINING_DIR, "lang_annotations", "auto_lang_ann.npy")
MAX_WORKERS  = 8   # 根据磁盘 I/O 和 CPU 性能调节
# ====================

def load_indices(ann_path):
    """加载并返回 anns["info"]["indx"] 列表"""
    anns = np.load(ann_path, allow_pickle=True).item()
    return anns["info"]["indx"]

def process_frame(task):
    """
    检查并修复单个 frame 的 .npz 文件。
    task 是一个三元组 (frame_idx, start_idx, end_idx)。
    """
    frame_idx, start_idx, end_idx = task
    npz_name = f"episode_{frame_idx:07d}.npz"
    npz_path = os.path.join(TRAINING_DIR, npz_name)

    if not os.path.exists(npz_path):
        return f"[MISSING] {npz_path}"

    # 检查 CRC
    try:
        with zipfile.ZipFile(npz_path) as zf:
            bad = zf.testzip()  # 返回首个 CRC 错误的条目名，或 None
        if bad:
            raise zipfile.BadZipFile(f"Bad entry: {bad}")
        return None  # 文件正常
    except zipfile.BadZipFile:
        # 决定用前一帧或后一帧替换
        if frame_idx > start_idx:
            repl_idx = frame_idx - 1
        else:
            repl_idx = frame_idx + 1

        repl_name = f"episode_{repl_idx:07d}.npz"
        repl_path = os.path.join(TRAINING_DIR, repl_name)
        if os.path.exists(repl_path):
            shutil.copyfile(repl_path, npz_path)
            return f"[REPLACE] 损坏: {npz_path} -> 用 {repl_path} 替换"
        else:
            return f"[ERROR] 损坏: {npz_path}，但替换文件不存在: {repl_path}"

def main():
    idx_list = load_indices(ANN_PATH)

    # 构建所有 (frame_idx, start_idx, end_idx) 任务列表
    tasks = []
    for start_idx, end_idx in idx_list:
        for frame_idx in range(start_idx, end_idx + 1):
            tasks.append((frame_idx, start_idx, end_idx))

    # 并行执行
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {executor.submit(process_frame, t): t for t in tasks}
        for future in as_completed(future_to_task):
            result = future.result()
            if result:
                print(result)

if __name__ == "__main__":
    main()
