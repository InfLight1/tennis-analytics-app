// Illustrative shot in metres. Depth runs from the near baseline toward the far baseline.
const drawFlight=(()=>{
 const el=id=>document.getElementById(id);
 const project=([x,y,z=0])=>{
  const depth=.47*y-.883*x, scale=23*38/(38+depth);
  return [(y*.883+x*.47)*scale,12-(depth*.45+z*.893)*scale,scale];
 };
 const line=pts=>pts.map((p,i)=>(i?'L':'M')+project(p).slice(0,2).join(' ')).join(' ');
 const path=(pts,style='')=>'<path d="'+line(pts)+'" '+style+'/>';
 const L=11.885,W=5.485,S=4.115;
 let court=path([[-W,-L],[W,-L],[W,L],[-W,L],[-W,-L]],'fill="#146044"');
 for(const x of [-S,S])court+=path([[x,-L],[x,L]]);
 for(const y of [-6.4,6.4])court+=path([[-S,y],[S,y]]);
 court+=path([[0,-6.4],[0,6.4]]);
 el('surface').innerHTML='<g stroke="#d4e6cf" stroke-width="1.5" fill="none">'+court+'</g>';
 const tape=Array.from({length:33},(_,i)=>[.4*(i-16),0,.914+.156*((i-16)/16)**2]);
 el('net').innerHTML=path([...tape,[6.4,0],[-6.4,0],tape[0]],'fill="url(#mesh)" stroke="#102e26"')+
 path(tape,'stroke="#fff" stroke-width="3" fill="none"')+[-6.4,6.4].map(x=>path([[x,0],[x,0,1.1]],'stroke="#eaf4dd" stroke-width="3"')).join('');
 // Gravity, mild topspin and horizontal drag. After contact retain less vertical than horizontal speed.
 const T=1.14,g=12.3,z0=1.04,vy=g*T/2-z0/T,drag=.36;
 const distance=t=>(1-Math.exp(-drag*t))/(1-Math.exp(-drag*T));
 const speed=drag/(Math.exp(drag*T)-1);
 const sample=t=>{
  const after=Math.max(t-T,0);
  const u=t<=T?distance(t):1+.74*speed*(1-Math.exp(-drag*after))/drag;
  const z=t<=T?z0+vy*t-g*t*t/2:(g*T-vy)*.69*after-5.25*after*after;
  return [-3.25+6.28*u,-11.2+20.7*u,.034+Math.max(0,z)];
 };
 const endTime=T+.36;
 const pts=Array.from({length:151},(_,i)=>sample(i/100));
 const [bx,by]=project(sample(T));
 el('ground').setAttribute('d',line([sample(0).slice(0,2),sample(T).slice(0,2)]));
 const set=(id,attrs)=>{for(const [k,v] of Object.entries(attrs))el(id).setAttribute(k,v)};
 return ms=>{
  const t=Math.min(endTime,ms/1480);
  const p=sample(t),[x,y,s]=project(p),[gx,gy]=project(p.slice(0,2));
  const hit=Math.max(0,1-Math.abs(t-T)/.038),r=s*.30;
  const ring=Math.max(0,Math.min(1,(t-T)/.36));
  set('impact',{cx:bx,cy:by,rx:6+ring*17,ry:2+ring*7,opacity:t<T?0:1-ring*.68});
  set('shade',{cx:gx,cy:gy,rx:r*(1+p[2]*.23),ry:r*.44,opacity:.88-p[2]*.165});
  set('route',{d:line([...pts.slice(0,Math.floor(t*100)+1),p])});
  set('shot',{transform:'translate('+x+' '+(y-r*.8)+') scale('+r/8*(1+hit*.12)+' '+r/8*(1-hit*.18)+') rotate('+(t*840)+')'});
 };
})();
