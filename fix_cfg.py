f = open('configs/tr3d/tr3d_scannet_seg_20class.py')
c = f.read()
f.close()
old = "dict(type='PointSegClassMapping'),"
new = "dict(type='PointSegClassMapping', valid_cat_ids=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39), max_cat_id=40),"
c = c.replace(old, new)
open('configs/tr3d/tr3d_scannet_seg_20class.py', 'w').write(c)
print('OK')
