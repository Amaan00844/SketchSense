const fs=require('fs'),vm=require('vm'),assert=require('assert')
const read=f=>fs.readFileSync('docs/'+f,'utf8')
new vm.Script(read('index.html').split('<script>')[1].split('</script>')[0])
const {labels,H,weights,metrics}=vm.runInNewContext(read('model.js')+'model',{atob})
const W=new Float32Array(Uint8Array.from(atob(weights),c=>c.charCodeAt(0)).buffer)
const {features,forward}=require('./docs/net')
const directional=vm.runInNewContext(read('directional.js')+'directionalModel')
assert.deepEqual(directional.labels,labels)
const predict=require('./docs/net').makePredictor({labels,H,weights},directional)
const stats={}
function record(name,p,k){
 const row=stats[name]??={total:0,correct:0,top5:0,appleCorrect:0,appleAsCat:0}
 const guess=p.indexOf(Math.max(...p))
 row.total++
 row.correct+=guess===k
 row.top5+=p.filter(v=>v>p[k]).length<5
 if(labels[k]==='apple'){
  row.appleCorrect+=guess===k
  row.appleAsCat+=labels[guess]==='cat'
 }
}
let seed=42,one=0,five=0
for(const [k,label] of labels.entries()){
 const a=require('./data/'+label+'.json')
 for(let i=a.length-1;i;i--){
  seed=(1664525*seed+1013904223)>>>0
  const j=Math.floor(seed/4294967296*(i+1))
  ;[a[i],a[j]]=[a[j],a[i]]
 }
 for(const s of a.slice(900)){
  const {p}=forward(features(s),W,H)
  record('original',p,k)
  record('updated',predict(s),k)
  const partial=s.slice(0,Math.ceil(s.length*.75))
  if(partial.length<s.length){
   record('partialOriginal',forward(features(partial),W,H).p,k)
   record('partialUpdated',predict(partial),k)
  }
  assert(Math.abs(p.reduce((a,b)=>a+b)-1)<1e-5)
  const rank=p.filter(v=>v>p[k]).length
  one+=rank===0;five+=rank<5
 }
}
assert.equal(one/2000,metrics.testTop1)
assert.equal(five/2000,metrics.testTop5)
console.table(stats)
