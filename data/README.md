# Data policy

- Do not commit secrets, `.env` files, database dumps, or generated model artifacts.
- Raw and processed literature must remain separated.
- Large corpus files should be tracked deliberately; use Git LFS or external artifact storage if needed.
- Production ingestion must be reproducible from versioned source data and scripts.
