
from rdkit import Chem
from collections import Counter

file_path = "data/tox21_10k_data_all.sdf/tox21_10k_data_all.sdf"

supplier = Chem.SDMolSupplier(file_path)

valid_count = 0
invalid_count = 0
all_properties = Counter()

for mol in supplier:
    if mol is None:
        invalid_count += 1
        continue

    valid_count += 1

    for prop in mol.GetPropNames():
        all_properties[prop] += 1

print("\nVALID MOLECULES:", valid_count)
print("INVALID MOLECULES:", invalid_count)

print("\nALL AVAILABLE PROPERTIES:")

for prop, count in all_properties.items():
    print(f"{prop}: {count}")
