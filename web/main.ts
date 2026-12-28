import * as T from 'three'
import '@fontsource/jersey-10/latin.css'
import './style.css'
import { startAudio, resetSteps, soundTick } from './sound'
import { arena } from './arena'
import { createBow } from './bow'
import { archer, arrowModel } from './archer'

interface Simulation {
  memory: WebAssembly.Memory
  step(forward:number,right:number,yaw:number,pitch:number,keys:number):void
  reset(seed:number,level:number):void
  cancel_draw():void
  policy_ptr():number
  policy_len():number
  agent_len():number
  tick_rate():number
  snapshot():number
  snapshot_len():number
}

startAudio()
const {instance}=await WebAssembly.instantiateStreaming(fetch('./mbow.wasm',{cache:'no-store'}))
const sim=instance.exports as unknown as Simulation
const dt=1/sim.tick_rate()
const state=new Float32Array(sim.memory.buffer,sim.snapshot(),sim.snapshot_len())
const prev=state.slice()
const canvas=document.querySelector('canvas')!
const menu=document.querySelector('section')!
const home=document.getElementById('home')!
const controls=document.getElementById('controls')!
const options=document.querySelector<HTMLButtonElement>('#options')!
const back=document.getElementById('back')!
const button=document.querySelector<HTMLButtonElement>('#play')!
const paused=document.getElementById('paused')!
const result=document.getElementById('result')!
const health=document.getElementById('health')!
const enemyHealth=document.getElementById('enemy-health')!
const enemyFill=enemyHealth.querySelector('span')!
const aim=document.getElementById('aim')!
const damage=document.getElementById('damage')!
for(let i=0;i<10;i++) health.append(document.createElement('span'))
function showHealth(){
  enemyHealth.setAttribute('aria-valuenow',String(state[11]))
  enemyFill.style.width=state[11]/20*100+'%'
  aim.hidden=state[3]===0
  damage.classList.toggle('dead',state[3]===0)
  health.setAttribute('aria-valuenow',String(state[3]))
  Array.from(health.children).forEach((heart,i)=>{
    heart.className=state[3]>=2*i+2?'full':state[3]===2*i+1?'half':'empty'
  })
}
const slider=document.querySelector<HTMLInputElement>('#sensitivity')!
const percent=document.querySelector('output')!
slider.value=localStorage.getItem('mbow.sensitivity')??slider.defaultValue
percent.value=slider.value+'%'
slider.addEventListener('input',()=>{
  percent.value=slider.value+'%'
  localStorage.setItem('mbow.sensitivity',slider.value)
})
const tag=document.getElementById('name')!
const renderer=new T.WebGLRenderer({canvas,antialias:true})
renderer.setPixelRatio(.5)
renderer.autoClear=false
renderer.shadowMap.enabled=true
renderer.shadowMap.type=T.PCFShadowMap
renderer.shadowMap.autoUpdate=false
const camera=new T.PerspectiveCamera(70,1,.035,220)
const scene=new T.Scene()
const driftClouds=arena(scene)
const bow=createBow()
const archers:ReturnType<typeof archer>[]=[]
let active:ReturnType<typeof archer>
const arrow=arrowModel()
const landingAge=new Float32Array((state.length-16)/8)
const arrows=Array.from({length:landingAge.length},()=>{
  const a=arrow.clone()
  scene.add(a)
  return a
})
function resize(){
  renderer.setSize(innerWidth,innerHeight,false)
  camera.aspect=innerWidth/innerHeight
  camera.updateProjectionMatrix()
}
resize()
window.addEventListener('resize',resize)

const keys=new Set<string>()
let playing=false,draw=false,sprint=false
let yaw=0,pitch=0,accumulator=0
let stride=0,prevStride=0,bob=0,prevBob=0
let fov=70,prevFov=70,drawAge=0
let sprintWindow=0,clock=performance.now()
let deathTicks=0

let level=0
let restart=0
let opponent=''
function setName(name:string){
  document.getElementById('identity')!.textContent=name
  enemyHealth.setAttribute('aria-label',name+' health')
}
function labelBot(){
  button.textContent=(paused.hidden?'Play':'Resume')+opponent
}
const rosterName=new URLSearchParams(location.search).get('bots')
const selecting=rosterName!==null
if(selecting){
  const agent=new Uint8Array(sim.memory.buffer,sim.policy_ptr(),sim.agent_len())
  const size=sim.policy_len()
  const preview=import.meta.env.DEV&&/^[a-z0-9-]+$/.test(rosterName)
  const label=preview?rosterName+' Bot ':'Bot '
  const file=preview?'rosters/'+rosterName+'.bin':'bots.bin'
  const response=await fetch('./'+file,{cache:'no-store'})
  const bots=new Uint8Array(await response.arrayBuffer())
  const count=16
  const extra=bots.subarray(1+count*size)
  if(!response.ok||bots.length<1+count*size||bots[0]>=count||
    (extra.length!==0&&extra.length!==sim.agent_len()-size)) throw Error('Invalid bot roster')
  const choices=document.getElementById('choices')!
  const roster=Array.from({length:count},(_,i)=>{
    const item=document.createElement('button')
    item.textContent=String(i)
    item.setAttribute('aria-label',label+i)
    item.onclick=()=>switchBot(i)
    choices.append(item)
    return item
  })
  let current=-1
  function switchBot(i:number){
    if(current===i) return
    current=i
    const offset=1+i*size
    agent.set(bots.subarray(offset,offset+size))
    agent.fill(0,size)
    if(i===bots[0]) agent.set(extra,size)
    roster.forEach((item,j)=>item.setAttribute('aria-pressed',String(j===i)))
    const name=label+i
    setName(name)
    document.title='mbow · '+name
    opponent=' against '+name
    paused.hidden=true
    labelBot()
    reset()
  }
  document.getElementById('roster')!.hidden=false
  document.getElementById('github')!.hidden=true
  document.getElementById('hint')!.hidden=false
  home.classList.add('selecting')
  switchBot(bots[0])
  window.addEventListener('keydown',e=>{
    if(!controls.hidden||e.altKey||e.metaKey||e.ctrlKey) return
    if(e.code!=='ArrowRight'&&e.code!=='ArrowLeft') return
    e.preventDefault()
    if(!e.repeat) switchBot((current+(e.code==='ArrowRight'?1:-1)+count)%count)
  })
}else{
  const difficulty=document.getElementById('difficulty')!
  const levels={easy:1,medium:2,hard:0}
  function choose(input:HTMLInputElement){
    level=levels[input.value as keyof typeof levels]
    setName(input.labels![0].textContent!.trim())
    paused.hidden=true
    reset()
    labelBot()
  }
  difficulty.querySelectorAll('input').forEach(input=>{
    input.checked=input.defaultChecked
    input.onchange=()=>choose(input)
  })
  difficulty.hidden=false
  choose(difficulty.querySelector<HTMLInputElement>('input:checked')!)
}
function reset(){
  const next=archers[level]??=archer((['red','yellow','blue'] as const)[level])
  if(active!==next){
    if(active) scene.remove(active.model,active.smoke)
    active=next
    scene.add(active.model,active.smoke)
  }
  clearTimeout(restart)
  landingAge.fill(0)
  damage.getAnimations().forEach(a=>a.cancel())
  resetSteps()
  accumulator=0
  deathTicks=0
  result.hidden=true
  sim.reset(crypto.getRandomValues(new Uint32Array(1))[0],level)
  sim.snapshot()
  prev.set(state)
  showHealth()
  yaw=pitch=bob=prevBob=stride=prevStride=drawAge=0
  fov=prevFov=70
  sprintWindow=0
  draw=sprint=false
  renderer.shadowMap.needsUpdate=true
}

function showControls(open:boolean){
  home.hidden=open
  controls.hidden=!open
  if(open) back.focus()
  else options.focus()
}
options.addEventListener('click',()=>showControls(true))
back.addEventListener('click',()=>showControls(false))
button.addEventListener('click',()=>canvas.requestPointerLock())
document.addEventListener('pointerlockchange',()=>{
  playing=document.pointerLockElement===canvas
  menu.hidden=playing
  health.hidden=!playing
  clock=performance.now()
  if(!playing){
    keys.clear()
    draw=sprint=false
    drawAge=sprintWindow=0
    sim.cancel_draw()
    sim.snapshot()
    paused.hidden=false
    labelBot()
  }
})
window.addEventListener('blur',()=>{
  if(playing) document.exitPointerLock()
})
window.addEventListener('keydown',e=>{
  if(!playing){
    if(e.code==='Escape'&&!controls.hidden) showControls(false)
    if(e.code==='Enter'&&!e.repeat&&controls.hidden&&document.activeElement?.matches('body,#difficulty input')) button.click()
    return
  }
  if(e.code==='Escape') return document.exitPointerLock()
  if(!['KeyW','KeyA','KeyS','KeyD','Space','ControlLeft','ShiftLeft'].includes(e.code)) return
  e.preventDefault()
  if(e.repeat) return
  keys.add(e.code)
  if(e.code==='KeyW'&&!draw&&!keys.has('ShiftLeft')&&!keys.has('KeyS')){
    sprint=sprintWindow>0||keys.has('ControlLeft')
    sprintWindow=sprint?0:7
  }
})
window.addEventListener('keyup',e=>{
  keys.delete(e.code)
  if(e.code==='KeyW') sprint=false
})
window.addEventListener('mousemove',e=>{
  if(!playing) return
  const sensitivity=T.MathUtils.degToRad(.15)*slider.valueAsNumber/100
  yaw-=e.movementX*sensitivity
  pitch=T.MathUtils.clamp(pitch-e.movementY*sensitivity,-Math.PI/2,Math.PI/2)
})
window.addEventListener('contextmenu',e=>e.preventDefault())
canvas.addEventListener('mousedown',e=>{
  if(playing&&state[3]>0&&e.button===2) draw=true
})
window.addEventListener('mouseup',e=>{
  if(e.button===2) draw=false
})

function tick(){
  prev.set(state)
  prevStride=stride
  prevBob=bob
  prevFov=fov
  const key=(k:string)=>Number(state[3]>0&&keys.has(k))
  const sneak=key('ShiftLeft')
  if(draw||sneak) sprintWindow=0
  else if(sprintWindow>0) sprintWindow--
  if(draw||sneak||!key('KeyW')||key('KeyS')) sprint=false
  else if(key('ControlLeft')) sprint=true
  sim.step(key('KeyW')-key('KeyS'),key('KeyD')-key('KeyA'),yaw,pitch,
    Number(sprint)+key('Space')*2+Number(draw)*4+sneak*8)
  sim.snapshot()
  for(let i=0;i<arrows.length;i++){
    const o=16+i*8
    if(state[o+6]===2&&prev[o+6]!==2) landingAge[i]=state[o+7]
  }
  const distance=Math.hypot(state[0]-prev[0],state[2]-prev[2])
  stride+=distance*.6*Math.PI
  const amplitude=state[1]===0?Math.min(.1,distance):0
  bob+=(amplitude-bob)*.4
  drawAge=draw?drawAge+1:0
  const target=70*(sprint?1.15:1)*(1-.15*state[4]**2)
  fov+=(target-fov)*.5
  soundTick(state,prev,yaw)
  if(state[11]===0) deathTicks++
  if(state[3]!==prev[3]||state[11]!==prev[11]) showHealth()
  if(state[3]<prev[3]) damage.animate([{opacity:1,offset:0}],340)
  if(result.hidden&&(state[3]===0||state[11]===0)){
    if(state[3]===0) draw=false
    if(state[3]===state[11]) result.textContent='Draw'
    else result.textContent=state[3]>0?'You win!':'You lost'
    result.hidden=false
    restart=window.setTimeout(reset,2000)
  }
}

const screenPos=new T.Vector3()
const velocity=new T.Vector3()
const forward=new T.Vector3(0,0,1)
const roll=new T.Quaternion()
const axis=new T.Vector3()
function frame(now:number){
  const {model:bot,pose,fall}=active
  driftClouds(now/1000)
  const delta=Math.max(0,Math.min((now-clock)/1000,.15))
  clock=now
  if(playing){
    accumulator+=delta
    while(accumulator>=dt){
      tick()
      accumulator-=dt
    }
  }
  const alpha=accumulator/dt
  const lerp=(i:number)=>T.MathUtils.lerp(prev[i],state[i],alpha)
  const alive=state[11]>0
  screenPos.set(lerp(8),lerp(9),lerp(10))
  if(bot.visible&&(!alive||!bot.position.equals(screenPos))) renderer.shadowMap.needsUpdate=true
  bot.position.copy(screenPos)
  if(alive) bot.rotation.y=Math.atan2(lerp(0)-bot.position.x,lerp(2)-bot.position.z)
  const speed=Math.hypot(state[8]-prev[8],state[10]-prev[10])
  pose(now/1000,state[15]>3,lerp(12),lerp(14),speed)
  fall(alive?0:(deathTicks-1+alpha)*dt)
  if(!alive&&bot.visible) roll.setFromAxisAngle(bot.getWorldDirection(axis),bot.rotation.z)
  const phase=T.MathUtils.lerp(prevStride,stride,alpha)
  const amount=T.MathUtils.lerp(prevBob,bob,alpha)
  const sway=Math.sin(phase)*amount
  const rise=Math.abs(Math.cos(phase))*amount
  camera.position.set(lerp(0),lerp(1)+1.62-.35*lerp(6),lerp(2))
  camera.rotation.set(pitch-T.MathUtils.degToRad(rise*5),yaw,T.MathUtils.degToRad(sway*3),'YXZ')
  if(!playing&&paused.hidden) camera.rotation.x=.09
  camera.translateX(sway*.5)
  camera.translateY(rise)
  camera.fov=T.MathUtils.lerp(prevFov,fov,alpha)
  camera.updateProjectionMatrix()
  camera.updateMatrixWorld()
  arrows.forEach((a,i)=>{
    const o=16+i*8,kind=state[o+6]
    a.visible=kind!==0 && !(kind===3&&!bot.visible)
    if(!a.visible) return
    if(kind===1 && state[o+7]>1) a.position.set(lerp(o),lerp(o+1),lerp(o+2))
    else a.position.fromArray(state,o)
    a.quaternion.setFromUnitVectors(forward,velocity.fromArray(state,o+3).normalize())
    if(kind===3){
      if(!alive){
        a.position.applyQuaternion(roll)
        a.quaternion.premultiply(roll)
      }
      a.position.add(bot.position)
    }
    if(kind===2){
      const t=(state[o+7]-landingAge[i]+alpha)*dt/.35
      if(t<1) a.rotateY(.16*Math.sin(6*Math.PI*t)*(1-t)**2)
    }
  })
  screenPos.copy(bot.position)
  screenPos.y+=2.1-.3*lerp(14)
  screenPos.project(camera)
  tag.hidden=!playing||!alive||screenPos.z>1||screenPos.z<0
  tag.style.left=(screenPos.x+1)*50+'%'
  tag.style.top=(1-screenPos.y)*50+'%'
  renderer.clear()
  renderer.render(scene,camera)
  if(playing&&state[3]>0) bow(renderer,camera.aspect,drawAge>0?drawAge-1+alpha:0,sway,rise)
  requestAnimationFrame(frame)
}
frame(clock)
button.disabled=false
options.disabled=false
