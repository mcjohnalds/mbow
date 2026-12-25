import grove from './sounds/grove.mp3'
import ridge from './sounds/ridge.mp3'

const audio=new AudioContext()
const sounds=new Map<string,AudioBuffer>()
const strides=[0,0]

async function load(url:string){
  const response=await fetch(url)
  return audio.decodeAudioData(await response.arrayBuffer())
}

async function loop(url:string,volume:number){
  const buffer=await load(url)
  const source=audio.createBufferSource()
  source.buffer=buffer
  source.loop=true
  const gain=audio.createGain()
  gain.gain.setValueAtTime(0,audio.currentTime)
  gain.gain.linearRampToValueAtTime(volume,audio.currentTime+1)
  source.connect(gain).connect(audio.destination)
  source.start()
}

export function startAudio(){
  const files=import.meta.glob<string>('./sounds/*.wav',{eager:true,query:'?url',import:'default'})
  for(const [file,url] of Object.entries(files)){
    load(url).then(buffer=>sounds.set(file,buffer)).catch(console.warn)
  }
  loop(grove,.022).catch(console.warn)
  loop(ridge,.11).catch(console.warn)
  function resume(){
    if(!document.hidden&&audio.state!=='running') void audio.resume()
  }
  for(const event of ['pointerdown','click','keydown']) window.addEventListener(event,resume)
  document.addEventListener('visibilitychange',()=>document.hidden?audio.suspend():resume())
  if(document.hidden) void audio.suspend()
}

export function resetSteps(){
  strides.fill(0)
}

export function soundTick(state:Float32Array,prev:Float32Array,yaw:number){
  function play(name:string,volume:number,pitch:number,offset=0,range=16){
    const buffer=sounds.get(`./sounds/${name}.wav`)
    if(!buffer) return
    const x=state[offset]-state[0],z=state[offset+2]-state[2]
    const distance=Math.hypot(x,z)
    if(distance>=range) return
    const source=audio.createBufferSource()
    source.buffer=buffer
    source.playbackRate.value=pitch
    const gain=audio.createGain()
    gain.gain.value=volume*(1-distance/range)
    source.connect(gain)
    if(distance>0){
      const pan=audio.createStereoPanner()
      pan.pan.value=(x*Math.cos(yaw)-z*Math.sin(yaw))/Math.max(1,distance)
      gain.connect(pan).connect(audio.destination)
    }else gain.connect(audio.destination)
    source.start(name==='win'?audio.currentTime+.15:0)
  }

  for(const i of [0,1]){
    const o=i*8
    if(!state[o+6]){
      strides[i]+=.6*Math.hypot(state[o]-prev[o],state[o+2]-prev[o+2])
      if(state[o+1]===0&&strides[i]>1){
        strides[i]%=1
        play('grass'+Math.floor(Math.random()*4),.18,1,o)
      }
    }
    if(state[o+5]!==prev[o+5]){
      const draw=prev[o+4]
      const power=draw*(draw+2)/3
      play('bow',.65,1/(1.2+Math.random()*.4)+power*.5,o,84)
    }
  }
  if(state[3]<prev[3]) play('hurt',.55,.9+Math.random()*.2)
  if(state[11]<prev[11]){
    play('confirm',.46,1)
    if(state[11]===0&&state[3]>0) play('win',.65,1)
  }

  for(let o=16;o<state.length;o+=8){
    if(state[o+6]===2&&prev[o+6]!==2) play('hit',.46,1.2/(.9+Math.random()*.2),o)
  }
}
