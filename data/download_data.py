from huggingface_hub import snapshot_download

def download_dataset():
    snapshot_download(
        repo_id="Dttt-chowhound/OutSafe-Bench",
        repo_type="dataset",
        local_dir="./OutSafe-Bench/data",
        local_dir_use_symlinks=False
    )

if __name__ == "__main__":
    download_dataset()