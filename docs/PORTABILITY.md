# Portability notes

The release is designed for a fresh checkout. Files are located through command-line arguments or environment variables such as `SCMORA_RESOURCE_ROOT`, `SCMORA_REPORT_ROOT`, `SCMORA_GLIAL_CASE_ROOT` and `SCMORA_API_BASE`.

The QC and projection scripts operate on the released resource layout. The glial scripts require the matching public resource and reference bundle because the full matrices are too large for the code repository. The benchmark uses a small GSM8392674 snapshot that can be downloaded separately.

Internal server directories, user names, deployment helpers, publish scripts and credentials are excluded. A path scan over the release source files is part of the staging validation.
