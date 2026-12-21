// Recompute the share of points lost when the report switches players.
document.addEventListener('DOMContentLoaded',()=>{
 if(window.AdvantageApp)return;
 const root=document.querySelector('#player, #fixTile');
 if(!root)return;
 const report=root.id==='player';
 document.body.classList.add(report?'review':'overview');
 function refresh(){
  if(report){
   const strip=root.querySelector('.strip');
   const ranked=root.querySelectorAll('#fixes .minus');
   const tag=strip?.querySelector('.tag');
   if(tag && tag.textContent.includes('#1 FIX') && ranked.length>1 &&
      ranked[0].firstChild.textContent===ranked[1].firstChild.textContent){
    const label=document.createElement('small');
    label.textContent='Tied for first';
    tag.replaceChildren(label);
    strip.setAttribute('aria-label','Tied for first');
   }
   const advice=root.querySelector('#fixes li:first-child .fold dd');
   const detail=strip?.querySelector('.what p');
   if(advice && detail && !strip.querySelector('.cue')){
    const cue=document.createElement('div');
    cue.className='cue';
    const heading=document.createElement('strong');
    heading.textContent=advice.previousElementSibling.textContent;
    cue.append(heading,advice.textContent.split(/(?<=[.!?])\s/)[0]);
    strip.append(cue);
    detail.hidden=true;
   }
  }
  const score=root.querySelector('.count .board-num, .score .board-num');
  if(!score)return;
  const total=Number(score.parentElement.querySelector('small')?.textContent.match(/of (\d+)/)?.[1]);
  const value=Number(score.firstChild.textContent);
  if(!total||!Number.isFinite(value)||value>total)return;
  const target=score.parentElement;
  target.classList.add('dial');
  target.style.setProperty('--share',100*value/total+'%');
 }
 new MutationObserver(refresh).observe(root,{childList:true,subtree:true});
 refresh();
});
