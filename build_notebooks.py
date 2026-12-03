"""Turn src/nbXX_name.py (cells split by '# %%') into notebooks/XX_name.ipynb.

'# %% [markdown]' starts a markdown cell; '# %% irlib' inserts src/irlib.py as a code cell.
Usage: python build_notebooks.py            (all notebooks)
       python build_notebooks.py nb00       (only sources whose name starts with nb00)
"""
import glob, os, re, sys
import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
IRLIB = open(os.path.join(HERE, "src", "irlib.py"), encoding="utf-8").read().strip("\n")
os.makedirs(os.path.join(HERE, "notebooks"), exist_ok=True)

for src_path in sorted(glob.glob(os.path.join(HERE, "src", "nb*.py"))):
    name = os.path.basename(src_path)[2:-3]                       # nb00_setup_data.py -> 00_setup_data
    if len(sys.argv) > 1 and not os.path.basename(src_path).startswith(sys.argv[1]):
        continue
    cells = []
    for block in re.split(r"^# %%", open(src_path, encoding="utf-8").read(), flags=re.M)[1:]:
        header, _, body = block.partition("\n")
        body = body.strip("\n")
        if header.strip() == "[markdown]":
            cells.append(nbformat.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#")
                                                                for l in body.splitlines())))
        elif header.strip() == "irlib":
            cells.append(nbformat.v4.new_code_cell(IRLIB))
        else:
            cells.append(nbformat.v4.new_code_cell(body))
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nbformat.validate(nb)
    out = os.path.join(HERE, "notebooks", f"{name}.ipynb")
    nbformat.write(nb, out)
    print(f"wrote notebooks/{name}.ipynb ({len(cells)} cells)")
