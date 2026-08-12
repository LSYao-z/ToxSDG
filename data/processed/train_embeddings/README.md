# train_embeddings

ESM2-3B residue embeddings for the 3,846 training peptides. One `<sequence>.npz` file per peptide; each contains the key `wildtype_seq` with shape `(L, 2560)` (L = peptide length).

- Files: 3,846 files
- Download: [Google Drive](https://drive.google.com/drive/folders/1jqRyOQ4KmU-qZOCJVh0XzSBzLeIBF3GO?usp=drive_link)

Download and place the files in this directory. Then run the integrity check from the repository root:

```bash
python code/check_data_integrity.py
```
