from pathlib import Path
import json
cells=[]
def add(src,kind='code'):
    c=dict(cell_type=kind,metadata={},source=src.splitlines(True))
    if kind=='code': c.update(outputs=[],execution_count=None)
    cells.append(c)
add("""# SketchSense • Train from scratch
Run on a fresh Colab runtime. The first sections rebuild the 20-class website using Node.js on CPU. Download the ZIP before disconnecting. The optional final experiment trains a separate TensorFlow CNN, preferably on GPU. Data from [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) (CC BY 4.0), filtered and rasterized locally.""",'markdown')
add("""import pathlib, subprocess, shutil
if not shutil.which('node'):
    subprocess.run(['apt-get','update','-qq'],check=True)
    subprocess.run(['apt-get','install','-y','nodejs'],check=True)
pathlib.Path('docs').mkdir(exist_ok=True)""")
for p in ['data.py','docs/net.js','docs/index.html','train.js','check.js']:
    add('%%writefile '+p+'\n'+Path(p).read_text())
add("""for cmd in [['python3','data.py'],['node','train.js'],['node','train.js','--directions'],['node','check.js']]:
    subprocess.run(cmd,check=True)
from google.colab import files
files.download(shutil.make_archive('SketchSense','zip','docs'))""")
add('## Optional CNN experiment\nUses the same 64 × 64 inputs and split. This produces a Keras checkpoint only. The website uses the two dense networks above.','markdown')
add("""%%writefile cnn-data.js
const fs=require('fs'),{pixels}=require('./docs/net')
"""+'const labels='+Path('train.js').read_text().split('const labels=')[1].split('const train=')[0]+"""
fs.writeFileSync('labels.json',JSON.stringify(labels))
const fd=fs.openSync('images.bin','w')
for(const l of labels)for(const s of shuffle(require('./data/'+l+'.json')))fs.writeSync(fd,pixels(s))
fs.closeSync(fd)""")
add("""subprocess.run(['node','cnn-data.js'],check=True)
import numpy as np, tensorflow as tf
tf.keras.utils.set_random_seed(42)
images=np.fromfile('images.bin',dtype='uint8').reshape(20,1000,64,64,1)
def split(a,b):
    return images[:,a:b].reshape(-1,64,64,1),np.repeat(np.arange(20),b-a)
L=tf.keras.layers
net=tf.keras.Sequential([L.Input((64,64,1)), L.Conv2D(16,3,activation='relu'), L.MaxPooling2D(),
 L.Conv2D(32,3,activation='relu'), L.MaxPooling2D(), L.Conv2D(64,3,activation='relu'),
 L.MaxPooling2D(), L.Flatten(), L.Dense(128,activation='relu'), L.Dropout(.3), L.Dense(20,activation='softmax')])
net.compile('adam','sparse_categorical_crossentropy',metrics=['accuracy',tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5)])
net.fit(*split(0,800),validation_data=split(800,900),epochs=15,batch_size=64,
 callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_accuracy',patience=3,restore_best_weights=True)])
print(net.evaluate(*split(900,1000),return_dict=True))
net.save('sketch.keras')
import zipfile
with zipfile.ZipFile('cnn.zip','w') as z:
    for name in ['sketch.keras','labels.json']: z.write(name)
files.download('cnn.zip')""")
for c in cells:
    if c['cell_type']=='code' and not c['source'][0].startswith('%%'): compile(''.join(c['source']),'cell','exec')
Path('SketchSense.ipynb').write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3')),nbformat=4,nbformat_minor=4),indent=1))
