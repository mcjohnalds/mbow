import * as T from 'three'
import '@fontsource/jersey-10/latin.css'
import './style.css'
import { arena } from './arena'
import { createBow } from './bow'
import { archer, arrowModel } from './archer'

interface Simulation {
  memory: WebAssembly.Memory
  step(forward:number,right:number,yaw:number,pitch:number,keys:number):void
  reset(seed:number):void
  cancel_draw():void
  tick_rate():number
  snapshot():number
  snapshot_len():number
}

const {instance}=await WebAssembly.instantiateStreaming(fetch('/mbow.wasm',{cache:'no-store'}))
const sim=instance.exports as unknown as Simulation
const dt=1/sim.tick_rate()
const state=new Float32Array(sim.memory.buffer,sim.snapshot(),sim.snapshot_len())
const prev=state.slice()
const canvas=document.querySelector('canvas')!
const menu=document.querySelector('section')!
const button=document.querySelector<HTMLButtonElement>('#play')!
const restart=document.getElementById('restart')!
const practice=new URLSearchParams(location.search).has('practice')
const result=document.getElementById('result')!
const score=document.getElementById('score')!
const mode=document.querySelector<HTMLAnchorElement>('#mode')!
const health=document.getElementById('health')!
const damage=document.getElementById('damage')!
let wins=0,losses=0,ended=false
if(practice){
  mode.href='/'
  mode.textContent='Duel the trained bot'
}
mode.addEventListener('click',e=>e.stopPropagation())
for(let i=0;i<10;i++) health.append(document.createElement('span'))
function showHealth(){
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
arena(scene)
const bow=createBow()
const {model:bot,pose}=archer()
scene.add(bot)
const arrow=arrowModel()
const arrows=Array.from({length:(state.length-16)/8},()=>{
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
let audio:AudioContext

function tone(from:number,to:number,volume:number,length:number){
  const wave=audio.createOscillator(),gain=audio.createGain(),start=audio.currentTime
  wave.type='triangle'
  wave.frequency.setValueAtTime(from,start)
  wave.frequency.exponentialRampToValueAtTime(to,start+length)
  gain.gain.setValueAtTime(volume,start)
  gain.gain.exponentialRampToValueAtTime(.001,start+length)
  wave.connect(gain).connect(audio.destination)
  wave.start(start)
  wave.stop(start+length)
}

function reset(){
  ended=false
  accumulator=0
  result.hidden=true
  sim.reset(crypto.getRandomValues(new Uint32Array(1))[0])
  sim.snapshot()
  prev.set(state)
  showHealth()
  yaw=pitch=bob=prevBob=stride=prevStride=drawAge=0
  fov=prevFov=70
  sprintWindow=0
  draw=sprint=false
  renderer.shadowMap.needsUpdate=true
}

document.getElementById('look')!.addEventListener('click',e=>e.stopPropagation())
menu.addEventListener('click',e=>{
  if(button.disabled) return
  if(e.target===restart||ended) reset()
  audio??=new AudioContext()
  void audio.resume()
  canvas.requestPointerLock()
})
document.addEventListener('pointerlockchange',()=>{
  playing=document.pointerLockElement===canvas
  menu.hidden=playing
  health.hidden=!playing||practice
  score.hidden=playing||practice||!wins&&!losses
  clock=performance.now()
  if(!playing){
    keys.clear()
    draw=sprint=false
    drawAge=sprintWindow=0
    sim.cancel_draw()
    sim.snapshot()
    button.textContent=ended?'Rematch':'Resume'
    restart.hidden=ended
  }
})
window.addEventListener('blur',()=>{
  if(playing) document.exitPointerLock()
})
window.addEventListener('keydown',e=>{
  if(!playing){
    if(e.code==='Enter'&&!e.repeat&&e.target!==restart&&e.target!==mode) button.click()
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
  if(playing&&e.button===2) draw=true
})
window.addEventListener('mouseup',e=>{
  if(e.button===2) draw=false
})

function tick(){
  prev.set(state)
  prevStride=stride
  prevBob=bob
  prevFov=fov
  const key=(k:string)=>Number(keys.has(k))
  const sneak=key('ShiftLeft')
  if(draw||sneak) sprintWindow=0
  else if(sprintWindow>0) sprintWindow--
  if(draw||sneak||!key('KeyW')||key('KeyS')) sprint=false
  else if(key('ControlLeft')) sprint=true
  sim.step(key('KeyW')-key('KeyS'),key('KeyD')-key('KeyA'),yaw,pitch,
    Number(sprint)+key('Space')*2+Number(draw)*4+sneak*8+Number(practice)*16)
  sim.snapshot()
  if(prev[11]===0 && state[11]>0) prev.set(state.subarray(8,11),8)
  const distance=Math.hypot(state[0]-prev[0],state[2]-prev[2])
  stride+=distance*.6*Math.PI
  const amplitude=state[1]===0?Math.min(.1,distance):0
  bob+=(amplitude-bob)*.4
  drawAge=draw?drawAge+1:0
  const target=70*(sprint?1.15:1)*(1-.15*state[4]**2)
  fov+=(target-fov)*.5
  if(prev[5]!==state[5]) tone(240,52,.19,.23)
  if(state[11]<prev[11]) tone(135,47,.23,.14)
  if(state[13]!==prev[13]) tone(360,100,.07,.19)
  if(state[3]<prev[3]){
    showHealth()
    tone(96,33,.36,.22)
    damage.animate([{opacity:1},{opacity:0}],340)
  }
  if(!practice&&(state[3]===0||state[11]===0)){
    ended=true
    playing=false
    if(state[3]===state[11]) result.textContent='Draw'
    else if(state[3]>0){
      wins++
      result.textContent='You win!'
    }else{
      losses++
      result.textContent='You lost'
    }
    result.hidden=false
    score.textContent='You  '+wins+'   /   '+losses+'  Bot'
    document.exitPointerLock()
  }
}

const screenPos=new T.Vector3()
const velocity=new T.Vector3()
const forward=new T.Vector3(0,0,1)
function frame(now:number){
  const delta=Math.max(0,Math.min((now-clock)/1000,.15))
  clock=now
  if(playing){
    accumulator+=delta
    while(playing&&accumulator>=dt){
      tick()
      accumulator-=dt
    }
  }
  const alpha=accumulator/dt
  const lerp=(i:number)=>T.MathUtils.lerp(prev[i],state[i],alpha)
  const alive=state[11]>0
  if(bot.visible!==alive||!bot.position.equals(screenPos.set(lerp(8),lerp(9),lerp(10)))){
    bot.position.set(lerp(8),lerp(9),lerp(10))
    bot.visible=alive
    renderer.shadowMap.needsUpdate=true
  }
  if(!practice) bot.rotation.y=Math.atan2(lerp(0)-bot.position.x,lerp(2)-bot.position.z)
  const speed=Math.hypot(state[8]-prev[8],state[10]-prev[10])
  pose(now/1000,state[15]>3,lerp(12),lerp(14),speed)
  const phase=T.MathUtils.lerp(prevStride,stride,alpha)
  const amount=T.MathUtils.lerp(prevBob,bob,alpha)
  const sway=Math.sin(phase)*amount
  const rise=Math.abs(Math.cos(phase))*amount
  camera.position.set(lerp(0),lerp(1)+1.62-.35*lerp(6),lerp(2))
  camera.rotation.set(pitch-T.MathUtils.degToRad(rise*5),yaw,T.MathUtils.degToRad(sway*3),'YXZ')
  camera.translateX(sway*.5)
  camera.translateY(rise)
  camera.fov=T.MathUtils.lerp(prevFov,fov,alpha)
  camera.updateProjectionMatrix()
  camera.updateMatrixWorld()
  arrows.forEach((a,i)=>{
    const o=16+i*8,kind=state[o+6]
    a.visible=kind!==0 && !(kind===3&&!alive)
    if(!a.visible) return
    if(kind===1 && state[o+7]>1) a.position.set(lerp(o),lerp(o+1),lerp(o+2))
    else a.position.fromArray(state,o)
    if(kind===3) a.position.add(bot.position)
    a.quaternion.setFromUnitVectors(forward,velocity.fromArray(state,o+3).normalize())
  })
  screenPos.copy(bot.position)
  screenPos.y+=2.1-.3*lerp(14)
  screenPos.project(camera)
  tag.hidden=ended||!alive||screenPos.z>1||screenPos.z<0
  tag.style.left=(screenPos.x+1)*50+'%'
  tag.style.top=(1-screenPos.y)*50+'%'
  const label='Bot  '+state[11]+' ♥'
  if(tag.textContent!==label) tag.textContent=label
  renderer.clear()
  renderer.render(scene,camera)
  bow(renderer,camera.aspect,drawAge>0?drawAge-1+alpha:0,sway,rise)
  requestAnimationFrame(frame)
}
reset()
frame(clock)
button.textContent='Click to play'
button.disabled=false
