import re

file_path = r"src\healthcare_hospitality_management_system\crew.py"
with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

content = re.sub(
    r'(config=self\.(agents|tasks)_config\["[a-zA-Z_]+"\]),',
    r'\1, # type: ignore[index]',
    content
)

with open(file_path, 'w', encoding='utf-8') as f:
    f.write(content)
print("Updated successfully")
