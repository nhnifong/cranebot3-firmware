"""Check a Stringman dataset built by recipes/stringman_cleans_dream.yaml against Dream's rules, register
Stringman's body with Dream (once), and upload the dataset. Starts no training and spends no credits.

Dream's dataset tools need av>=17, and lerobot pins av<16, so run this from a venv of its own, with the
repo's src on the path (this module needs only numpy):

    python3 -m venv ~/dream-upload-env
    ~/dream-upload-env/bin/pip install "dreamlabs-client[datasets]"
    TMPDIR=/home/nhn/data_scratch PYTHONPATH=src ~/dream-upload-env/bin/python \
        -m nf_robot.ml.dream_one.upload_dataset --root /home/nhn/data_scratch/stringman_cleans_dream

TMPDIR: the upload first writes the whole dataset, uncompressed, to the temp folder.
"""

import argparse

from nf_robot.ml.dream_one.stringman_kinematics import FINETUNE_EMBODIMENT

EMBODIMENT_NAME = "stringman-eef"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="the built dataset's local root")
    parser.add_argument("--name", default="stringman-cleans-dream", help="the dataset's name on Dream")
    parser.add_argument("--check-only", action="store_true", help="run the local check and stop; nothing is sent")
    args = parser.parse_args()

    import dream

    config = FINETUNE_EMBODIMENT
    client = dream.DreamClient()

    report = client.validate_dataset(args.root, config)  # local, sends nothing
    if not report.ok:
        raise SystemExit(report.error)
    print(f"{report.episodes} episodes, {report.frames} frames, fps {report.fps}, cameras {report.video_keys}")
    for line in report.warnings:
        print("WARNING", line)
    if args.check_only:
        return

    try:
        embodiment = client.add_embodiment(EMBODIMENT_NAME, config)
        print("registered", embodiment.name)
    except dream.DreamServerError as error:
        if error.code != "conflict":
            raise
        embodiment = next(e for e in client.get_embodiments() if e.name.endswith(f"/{EMBODIMENT_NAME}"))
        if embodiment.embodiment_config != config:
            raise SystemExit(f"{embodiment.name} is registered with a different config; register under a new name")
        print("reusing", embodiment.name)

    dataset = client.upload_dataset(args.root, args.name, embodiment.name)
    print("dataset id:", dataset.id, dataset.status, "(save the id)")


if __name__ == "__main__":
    main()
