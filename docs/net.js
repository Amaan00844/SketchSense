function pixels(strokes){
 const xs=strokes.flatMap(s=>s[0]),ys=strokes.flatMap(s=>s[1])
 const x=Math.min(...xs),y=Math.min(...ys),w=Math.max(...xs)-x,h=Math.max(...ys)-y
 const scale=54/Math.max(w,h,1), img=new Uint8Array(4096)
 for(const [X,Y] of strokes){
  let a,b
  for(let i=0;i<X.length;i++){
   const c=32+(X[i]-x-w/2)*scale,d=32+(Y[i]-y-h/2)*scale
   if(!i){a=c;b=d}
   const n=Math.ceil(Math.hypot(c-a,d-b)*2)||1
   for(let j=0;j<=n;j++){
    const u=a+(c-a)*j/n,v=b+(d-b)*j/n
    for(let r=Math.floor(v)-1;r<=v+1.5;r++)
     for(let k=Math.floor(u)-1;k<=u+1.5;k++)
      if((k+.5-u)**2+(r+.5-v)**2<=2.25)img[r*64+k]=1
   }
   a=c;b=d
  }
 }
 return img
}
function features(s){
 const f=new Float32Array(256)
 pixels(s).forEach((v,i)=>{if(v)f[(i>>8)*16+((i%64)>>2)]+=1/16})
 return f
}
function forward(x,W,H){
 const h=new Float32Array(H),p=new Float32Array(20)
 for(let i=0;i<=256;i++){
  const v=i===256?1:x[i]
  if(v)for(let j=0;j<H;j++)h[j]+=v*W[i*H+j]
 }
 for(let j=0;j<=H;j++){
  const v=j===H?1:h[j]=Math.max(0,h[j])
  if(v)for(let k=0;k<20;k++)p[k]+=v*W[257*H+j*20+k]
 }
 const m=Math.max(...p)
 let z=0
 for(let k=0;k<20;k++)z+=p[k]=Math.exp(p[k]-m)
 return {h,p:p.map(v=>v/z)}
}
if(typeof module!=='undefined')module.exports={features,forward,pixels}

// Pool segment orientations into overlapping spatial cells.
function directions(strokes){
 const xs=strokes.flatMap(s=>s[0]),ys=strokes.flatMap(s=>s[1])
 const x=Math.min(...xs),y=Math.min(...ys),w=Math.max(...xs)-x,h=Math.max(...ys)-y
 const scale=6/Math.max(w,h,1),f=new Float32Array(256)
 let length=0
 for(const [X,Y] of strokes){
  for(let i=1;i<X.length;i++){
   const dx=X[i]-X[i-1],dy=Y[i]-Y[i-1],len=Math.hypot(dx,dy)*scale
   if(!len)continue
   length+=len
   const angle=(Math.atan2(dy,dx)/Math.PI+1)*5,bin=Math.floor(angle),r=angle-bin
   const n=Math.ceil(len*4)
   for(let j=0;j<n;j++){
    const t=(j+.5)/n
    const u=3+(X[i-1]+dx*t-x-w/2)*scale,v=3+(Y[i-1]+dy*t-y-h/2)*scale
    for(let a=Math.floor(u);a<=Math.floor(u)+1;a++)
     for(let b=Math.floor(v);b<=Math.floor(v)+1;b++){
      if(a<0||a>6||b<0||b>6)continue
      const mass=(1-Math.abs(a-u))*(1-Math.abs(b-v))*len/n
      const k=(a+7*b)*5
      f[k+bin%5]+=mass*(1-r)
      f[k+(bin+1)%5]+=mass*r
     }
   }
  }
 }
 for(let i=0;i<245;i++)f[i]=Math.sqrt(Math.min(2,f[i]))
 f[245]=w*scale/3;f[246]=h*scale/3
 f[247]=Math.min(2,length/30)
 f[248]=Math.min(2,strokes.length/5)
 return f
}
if(typeof module!=='undefined')module.exports.directions=directions

function makePredictor(base,oriented){
 const decode=m=>new Float32Array(Uint8Array.from(atob(m.weights),c=>c.charCodeAt(0)).buffer)
 const W=decode(base),D=decode(oriented)
 return strokes=>{
  const scores=new Float64Array(base.labels.length)
  for(const s of [strokes,strokes.map(([X,Y])=>[X.map(x=>-x),Y])]){
   const a=forward(features(s),W,base.H).p
   const b=forward(directions(s),D,oriented.H).p
   for(let i=0;i<scores.length;i++)scores[i]+=.125*Math.log(a[i]+1e-30)+.375*Math.log(b[i]+1e-30)
  }
  const max=Math.max(...scores),exp=scores.map(v=>Math.exp(v-max))
  const sum=exp.reduce((a,b)=>a+b)
  return exp.map(v=>v/sum)
 }
}
if(typeof module!=='undefined')module.exports.makePredictor=makePredictor
