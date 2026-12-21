const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)];
const line=document.body.classList.contains('line'), motion=matchMedia('(prefers-reduced-motion: reduce)');
if(window.Site && Site.session()){
 let coach=false;
 try {coach=localStorage.getItem('advantage_role')==='coach'} catch {}
 $('nav a[href="/account"]').textContent=coach?'Team':'Account';
 if(coach)all('a[href="/app"]').forEach(a=>a.remove());
 all('a[href="/new"]').forEach(a=>a.textContent='New match');
}
const menu=$('header button');
function toggle(open){$('header').classList.toggle('open',open);menu.setAttribute('aria-expanded',open);menu.textContent=open?'Close':'Menu'}
menu.onclick=()=>toggle(!$('header').classList.contains('open'));
document.addEventListener('click',e=>{if(e.target!==menu)toggle(false)});
document.addEventListener('keydown',e=>{if(e.key==='Escape')toggle(false)});
const story=$('.story'),chapters=all('.chapters button'),articles=all('article');
const netErrors=6;
const points=[[100,267],[128,272],[156,266],[185,273],[214,267],[242,272],[106,443],[223,388],[125,15],[278,105]];
const maps=all(".dots").map((group,index)=>points.map(([x,y],i)=>{const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('cx',x);c.setAttribute('cy',y);c.setAttribute('r',7);c.setAttribute('fill',i<netErrors?'#ff9877':'#f8f6da');group.append(c);return c}));
const dots=maps[1];

const clamp=x=>Math.max(0,Math.min(1,x));
const ease=t=>1-Math.pow(1-t,3);
const art=$('.art'),intro=$('.intro'),frame=$('.frame'),court=$('.pin svg'),number=$('.number span');
const lines=all('.pin figure:not(.practice) svg>path');
lines.forEach(path=>{path.setAttribute('pathLength','1');path.style.strokeDasharray='1'});
const reveals=all('.bars hr');
const pulses=dots.slice(0,netErrors).map(dot=>{
 const ring=dot.cloneNode();ring.setAttribute('fill','none');ring.setAttribute('stroke','#ffae90');ring.setAttribute('stroke-width',2);dot.before(ring);return ring;
});
const tracks=new Map();
let stage=-1,started=0,requested=false;
function tick(){if(!requested){requested=true;requestAnimationFrame(update)}}
const rail=$('.rail'),tabs=$('.chapters');

const panel=$('.pin'),last=articles.length-1;
let velocity=0,slide=0,drag=null,previousFrame=0,reducedChapter=0;
const travel=()=>Math.max(1,story.offsetHeight-panel.offsetHeight);
const limit=value=>Math.min(last,Math.max(0,value));
// Smoothly ease through the reading positions. The derivative always stays positive.
const chapterPosition=x=>x-.54*Math.sin(2*Math.PI*x)/(2*Math.PI)-.20*Math.sin(4*Math.PI*x)/(4*Math.PI);
function scrollPosition(chapter){
 let low=0,high=last;
 for(let n=0;n<22;n++){
  const mid=(low+high)/2;
  if(chapterPosition(mid)<chapter)low=mid;else high=mid;
 }
 return (low+high)/2;
}
function go(index,behavior='smooth'){
 const value=limit(index);
 if(motion.matches){reducedChapter=Math.round(value);tick();return}
 window.scrollTo({top:story.offsetTop+scrollPosition(value)*travel()/last,behavior});
}
chapters.forEach((button,i)=>button.onclick=()=>go(i));
panel.addEventListener('keydown',e=>{
 if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
 e.preventDefault();
 const current=chapters.includes(e.target)?chapters.indexOf(e.target):stage;
 const index=limit(current+(e.key==='ArrowRight'?1:-1));
 go(index);
 if(e.target!==rail)chapters[index].focus({preventScroll:true});
});
panel.addEventListener('wheel',e=>{
 if(motion.matches||e.ctrlKey||Math.abs(e.deltaX)<=Math.abs(e.deltaY))return;
 const bounds=story.getBoundingClientRect();
 if(bounds.top>1||bounds.bottom<panel.offsetHeight-1)return;
 const unit=e.deltaMode===1?16:e.deltaMode===2?rail.clientWidth:1;
 const position=chapterPosition(limit(-bounds.top*last/travel()));
 const next=limit(position+.64*e.deltaX*unit/rail.clientWidth);
 if(next!==position){e.preventDefault();go(next,'instant')}
},{passive:false});
rail.addEventListener('pointerdown',e=>{
 if(!e.isPrimary||e.button!==0||motion.matches)return;
 drag={id:e.pointerId,x:e.clientX,y:e.clientY,base:slide};
 rail.setPointerCapture(e.pointerId);
});
rail.addEventListener('pointermove',e=>{
 if(!drag||e.pointerId!==drag.id)return;
 const dx=drag.x-e.clientX;
 if(!drag.lock&&Math.abs(dx)>7&&Math.abs(dx)>Math.abs(drag.y-e.clientY)*1.3)drag.lock=true;
 if(drag.lock)go(drag.base+dx/rail.clientWidth,'instant');
});
rail.addEventListener('lostpointercapture',()=>{drag=null});
// Both gesture axes and chapter shortcuts share the page's scroll coordinate.
// Dampen coarse mouse-wheel deltas without quantizing the final position.
function slideMatch(now,reduce,rect){
 const pixels=travel(),distance=-rect.top;
 const target=reduce?reducedChapter:chapterPosition(limit(distance*last/pixels));
 // Idle time isn't motion time. Limit acceleration and speed in panels/second.
 const elapsed=now-previousFrame;
 const dt=elapsed>80?1/60:Math.max(0,Math.min(elapsed,34))/1000;
 previousFrame=now;
 if(reduce||drag?.lock||rect.top>innerHeight||rect.bottom<0||stage<0){
  slide=target;
  velocity=0;
 }else{
  const gap=target-slide;
  if(velocity*gap<0)velocity=0;
  const desired=Math.sign(gap)*Math.min(1.02,5.4*Math.abs(gap));
  velocity+=(desired-velocity)*(1-Math.exp(-dt/.085));
  const step=velocity*dt;
  if(Math.abs(step)>=Math.abs(gap)||Math.abs(gap)*rail.clientWidth<.15){
   slide=target;
   velocity=0;
  }else{
   slide+=step;
   tick();
  }
 }
 const index=Math.round(slide);
 if(stage!==index){
  stage=index;started=now;
  articles.forEach((article,i)=>{
   article.setAttribute('aria-hidden',i!==index);
   chapters[i].classList.toggle('active',i===index);
   chapters[i].setAttribute('aria-pressed',i===index);
  });
 }
 articles.forEach((article,i)=>{
  article.style.transform='translate3d('+((i-slide)*100)+'%,0,0)';
 });
 tabs.style.setProperty('--travel',slide*100+'%');
}
function update(now=performance.now()){
 requested=false;
 const h=innerHeight,desk=innerWidth>800,reduce=motion.matches;
 const rect=story.getBoundingClientRect(),f=frame.getBoundingClientRect(),proof=$('.proof').getBoundingClientRect();
 const positions=reveals.map(el=>el.getBoundingClientRect().top);
 const hero=reduce?0:clamp(scrollY/h);
 $(".scroll").style.opacity=1-clamp(hero*11);const wipe=ease(clamp(hero*1.35));
 if(desk){
  const mask=k=>'polygon('+(62+k-34*wipe)+'% 0,100% 0,100% 100%,'+(32+k-35*wipe)+'% 100%)';
  art.style.clipPath=mask(0);
  art.firstElementChild.style.clipPath=mask(1+5*wipe);
  art.firstElementChild.style.transform='scale('+(1+wipe*.15)+')';
  intro.style.transform='translateX('+(-wipe*16)+'vw)';
  intro.style.opacity=1-clamp(hero*5);intro.inert=hero>=.2;
 }else{
  art.style.clipPath=art.firstElementChild.style.clipPath='';
  art.firstElementChild.style.transform='scale('+(1+hero*.12)+')';
  intro.style.transform='';intro.style.opacity=1;intro.inert=false;
 }
 // Short, independently timed reveals. Scrolling never waits for a transition.
 function time(key,on,duration,delay=0){
  if(reduce)return 1;
  if(!on){tracks.delete(key);return 0}
  if(!tracks.has(key))tracks.set(key,now);
  const t=clamp((now-tracks.get(key)-delay)/duration);
  if(t<1)tick();return t;
 }
 const scan=reduce?1:smooth(time(frame,f.top<h*.83,1140));
 negative.style.clipPath='inset(0 0 0 '+scan*100+'%)';
 frame.style.setProperty('--scan',scan*100+'%');
 frame.style.setProperty('--light-on',scan>0&&scan<1?1:0);
 $('.mark').style.strokeDashoffset=1-time('calibrate',f.top<h*.68,980,180);
 $('.mark').style.opacity=reduce?0:.78;
 reveals.forEach((el,i)=>{
  el.style.transform='scaleX('+ease(time(el,positions[i]<h*.92,740,i*65))+')';
 });
 const flip=time(number,proof.top<h*.91,820);
 [...number.children].forEach((digit,i)=>digit.style.transform='rotateX('+(-89*(1-ease(clamp(flip*1.35-i*.35))))+'deg)');
 slideMatch(now,reduce,rect);
 const t=reduce?1:clamp((now-started)/1050);
 if(t<1&&stage===1)tick();
 const drawn=time(court,rect.top<h*.86,810);
 lines.forEach(path=>path.style.strokeDashoffset=1-ease(drawn));



 maps.forEach((group,n)=>group.forEach((dot,i)=>{
  const pop=ease(clamp((drawn-.28-i*.038)*4));
  dot.style.opacity=n===1&&i>=netErrors?.14:pop;
  dot.setAttribute('r',pop*(n===1&&i<netErrors?10:6.5));
  if(n===1&&i<netErrors){
   const pulse=clamp((t-i*.095)*1.5);
   pulses[i].style.opacity=stage===1?1-pulse:0;
   pulses[i].setAttribute('r',10+23*pulse);
  }
 }));
 setFlight(slide>1.04&&rect.bottom>0&&rect.top<h&&!document.hidden,reduce);
 const team=coaches.getBoundingClientRect();
 coaches.style.setProperty('--shift',reduce?'0%':(clamp((h-team.top)/(h+team.height))-.5)*22+'%');
}
const coaches=$('#coaches');
let loopStart=null,flightFrame=null,flightMode='';
const flightLayer=document.createElementNS('http://www.w3.org/2000/svg','g');
$('.practice svg').append(flightLayer);
flightLayer.append($('#impact'),$('#route'),$('#shot'));
const shade=$('#shade');
function paintShot(ms,opacity){
 drawFlight(ms);
 flightLayer.style.opacity=opacity;
 shade.style.opacity=opacity;
}
function animateShot(now){
 if(loopStart===null)loopStart=now;
 const elapsed=(now-loopStart)%3250;
 paintShot(elapsed,Math.min(clamp(elapsed/160),clamp((3250-elapsed)/320)));
 flightFrame=requestAnimationFrame(animateShot);
}
function setFlight(visible,reduce){
 const mode=reduce?'still':visible?'loop':'hidden';
 if(mode===flightMode)return;
 flightMode=mode;
 cancelAnimationFrame(flightFrame);
 loopStart=null;
 if(mode==='loop')flightFrame=requestAnimationFrame(animateShot);
 else paintShot(2400,reduce?1:0);
}
document.addEventListener('visibilitychange',tick);
const negative=frame.firstElementChild.cloneNode();negative.className='negative';negative.alt='';frame.firstElementChild.after(negative);
number.innerHTML='<i>1</i><i>7</i>';
const smooth=x=>x*x*(3-2*x);
const mix=(a,b,t)=>a+(b-a)*t;
['scroll','resize','load','pageshow'].forEach(event=>addEventListener(event,tick,{passive:true}));
motion.addEventListener('change',tick);document.addEventListener('toggle',tick,true);update();
