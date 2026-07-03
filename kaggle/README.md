# Kaggle publishing notes

This folder contains optional metadata and run notes. Kaggle may require editing `kernel-metadata.json` to match your username and notebook slug.

Because the competition has no provided dataset, add public datasets manually in the Kaggle UI before the final run. Do not upload private text corpora.

Recommended final notebook settings:

- Accelerator: T4 GPU if available, otherwise CPU.
- Internet: off unless public dataset download is explicitly allowed by the host.
- Visibility: public before final Writeup submission.
- Final code setting: `OFFICIAL_4B = True`.

After the notebook finishes, attach `/kaggle/working/lena4b_report.json` and generated PNGs as evidence if Kaggle allows output artifacts in the writeup media gallery.
