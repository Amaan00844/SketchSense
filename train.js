const fs=require('fs'),{features,forward}=require('./docs/net')
const directional=process.argv.includes('--directions')
const extract=directional?require('./docs/net').directions:features
const labels=fs.readdirSync('data').filter(f=>f.endsWith('.json')).sort().map(f=>f.slice(0,-5))
if(labels.length!==20)throw Error('Run python3 data.py first')
let seed=42
function rand(){seed=(1664525*seed+1013904223)>>>0;return seed/4294967296}
function shuffle(a){for(let i=a.length-1;i;i--){let j=Math.floor(rand()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const train=[],valid=[],test=[],H=128
labels.forEach((l,k)=>shuffle(require('./data/'+l+'.json')).forEach((s,i)=>{
 ;(i<800?train:i<900?valid:test).push([extract(s),k])
}))
let W=Float32Array.from({length:257*H+(H+1)*20},()=>.26*(rand()-.5))
const g=W.map(()=>0),velocity=g.slice(),dh=new Float32Array(H)
function score(set){
 let one=0,five=0
 for(const [x,k] of set){
  const {p}=forward(x,W,H),rank=p.filter(v=>v>p[k]).length
  one+=rank===0;five+=rank<5
 }
 return [one/set.length,five/set.length]
}
let best=-1,saved,epoch
for(let e=1;e<=24;e++){
 let count=0
 for(const [x,k] of shuffle(train)){
  const {p,h}=forward(x,W,H)
  p[k]--
  for(let j=0;j<=H;j++){
   const v=j===H?1:h[j]
   let d=0
   if(v)for(let t=0;t<20;t++){
    const a=257*H+j*20+t
    g[a]+=v*p[t];d+=W[a]*p[t]
   }
   if(j<H)dh[j]=d
  }
  for(let i=0;i<=256;i++){
   const v=i===256?1:x[i]
   if(v)for(let j=0;j<H;j++)g[i*H+j]+=v*dh[j]
  }
  if(++count%32===0){
   for(let i=0;i<W.length;i++){
    velocity[i]=.9*velocity[i]+g[i]/32
    W[i]-=(e<=15?.045:.012)*velocity[i]
   }
   g.fill(0)
  }
 }
 const [acc]=score(valid)
 console.log(e,acc)
 if(acc>best){best=acc;saved=W.slice();epoch=e}
}
W=saved
const metrics={epoch,validation:best,testTop1:score(test)[0],testTop5:score(test)[1]}
console.log(metrics)
const output=directional?'docs/directional.js':'docs/model.js'
const name=directional?'directionalModel':'model'
const payload={labels,H,metrics,weights:Buffer.from(W.buffer).toString('base64')}
fs.writeFileSync(output,'const '+name+'='+JSON.stringify(payload)+';\n')
