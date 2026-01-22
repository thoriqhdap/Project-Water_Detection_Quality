content = open('app/components/results.py', 'r', encoding='utf-8').read()

# Fix key names
content = content.replace("['mask_overlay']", "['segmentation']")
content = content.replace("['masked_image']", "['masked']")
content = content.replace("['comparison']", "['original']")

open('app/components/results.py', 'w', encoding='utf-8').write(content)
print('Done! Key names fixed.')
