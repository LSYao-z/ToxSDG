# test_embeddings

ESM2-3B residue embeddings for the 546 test peptides. One `<sequence>.npz` file per peptide; each contains the key `wildtype_seq` with shape `(L, 2560)` (L = peptide length).

- Files: 546 files
- Download: [Google Drive](https://drive.google.com/drive/folders/1mgxMLWFwb-bM1YsuTfO5NS9oZ3hgYeQX?usp=drive_link)

Download and place the files in this directory. Then run the integrity check from the repository root:

```bash
python code/check_data_integrity.py
```
