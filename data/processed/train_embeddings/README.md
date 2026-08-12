# train_embeddings

ESM2-3B residue embeddings for the 3,846 training peptides. One `<sequence>.npz` file per peptide; each contains the key `wildtype_seq` with shape `(L, 2560)` (L = peptide length).

- Files: 3,846 files
- Download: [GitHub Releases](https://github.com/LSYao-z/ToxSDG/releases/download/v1.0/train_embeddings.zip)

Download and place the files in this directory. Then run the integrity check from the repository root:

```bash
python code/check_data_integrity.py
```
