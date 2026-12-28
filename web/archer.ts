import * as T from 'three'
import { Blocks, Grid, generator } from './blocks'
import { bowModel } from './bow'

const skin:Record<string,number> = {
  h:0x432620,H:0x5b3525,b:0x71432c,
  s:0xe9a16c,S:0xfabe85,t:0xc57954,m:0x8d473d,
  w:0xfaf3d8,e:0x135664,
  r:0xbf2027,R:0xe5352e,d:0x8f1a23,D:0x671a24,
  p:0x333750,P:0x434861,n:0x24263c,
  g:0x9a9896,l:0xe4dac5,
}

const jackets={
  yellow:{...skin,r:0xe8a51b,R:0xfbd038,d:0xb87510,D:0x865013},
  blue:{...skin,r:0x2263c5,R:0x4095f4,d:0x184494,D:0x172e64},
  red:skin,
}

function part(front:string[],depth:number,side:string[],back:string[],top:string,bottom:string,palette=skin) {
  const grid=new Grid()
  const width=front[0].length
  const random=generator(width*depth+front.length)
  for(let y=0;y<front.length;y++) for(let x=0;x<width;x++) for(let z=0;z<depth;z++){
    let key=front[y][x]
    if(z===0) key=back[y][width-1-x]
    else if(z<depth-1) {
      if(x===0||x===width-1) key=side[y][z]
      else if(y===0) key=top
      else if(y===front.length-1) key=bottom
      else continue
    }
    const color=palette[key]
    const tone=(Math.floor(random()*4)-2)*0x030303
    grid.set(x,-y-1,z,color+tone)
  }
  const body=grid.build()
  body.position.set(-width/2,0,-depth/2)
  const pivot=new T.Group()
  pivot.add(body)
  return pivot
}

export function archer(color:keyof typeof jackets) {
  const jacket=jackets[color]
  const model=new T.Group()
  const head=part([
    'hHHbHHhH',
    'HbHHbHHh',
    'hhHssHbh',
    'hssSSssh',
    'swessews',
    'tsssstss',
    'sssmmsSs',
    'tsssssst',
  ],8,[
    'hHHbHHhH','HHbHHhHb','HhHHhHHh','hHHhHHhs',
    'hhHhsshS','hHhhstss','hhhhtsss','hhhtssss',
  ],[
    'HHhHHbHh','hHHbHHHH','HHhHhhHb','hHHbHHHh',
    'hHHHhHhh','hhHHhhHh','hhhhhhhH','hhhttthh',
  ],'H','t')
  head.position.y=32
  const chest=part([
    'drtsstrd','RrdttdrR','RRwddwRR','RRwrrwRR',
    'rRwrRwRr','rRgrRgRr','rRRRRRRr','rrRRRRrr',
    'rrddddrr','rdrRRrdr','rdrrrrdr','dddddddd',
  ],4,Array(12).fill('drrr'),[
    'dRRRRRRd','rrRRRRrr','drrrrrrd','rddddddr',
    'RrdDddrR','RRrrrrRR','rRRRRRRr','rRRRRRRr',
    'rRRRRRRr','rRRRRRRr','rrrrrrrr','dddddddd',
  ],'r','d',jacket)
  chest.position.y=24
  model.add(head,chest)
  const arms:T.Group[]=[],legs:T.Group[]=[]
  for(const side of [-1,1]){
    const pants=['nnnn','pPpp','pppp','ppPp','pppp','pPpp','pppp','ppnp','nnnn','rrrd','rllr','llll']
    const leg=part(pants,4,pants,pants,'n','g',jacket)
    leg.position.set(side*2,12,0)
    legs.push(leg)
    const sleeve=['rRRr','RRRR','RRRr','rrrr','llll','rrrr','rRrr','rrrr','dddd','tsss','sSSs','tsss']
    const arm=part(sleeve,4,sleeve,sleeve,'R','t',jacket)
    arm.position.set(side*6,24,0)
    arms.push(arm)
    model.add(leg,arm)
  }
  const weapon=bowModel()
  weapon.scale.setScalar(.72)
  weapon.position.set(0,-10.5,2.25)
  weapon.rotation.set(.42,-.55,.46,'YXZ')
  arms[0].add(weapon)
  const drawn=[1,2,3].map(stage=>{
    const bow=bowModel(stage)
    bow.scale.setScalar(.72)
    bow.position.set(-3,22,11)
    bow.rotation.y=Math.PI/2
    model.add(bow)
    return bow
  })
  model.scale.setScalar(1.84/32)
  const smoke=new T.Group()
  const cube=new T.BoxGeometry()
  const dust=new T.MeshLambertMaterial({color:0xfff4dd})
  const random=generator(357)
  const puffs=Array.from({length:26},()=>{
    const puff=new T.Mesh(cube,dust)
    smoke.add(puff)
    return {puff,x:random()*1.8,y:random(),z:random()-.5,size:.14+.23*random()}
  })
  const material=new T.MeshLambertMaterial({vertexColors:true})
  model.traverse(child=>{
    if(child instanceof T.Mesh) child.material=material
  })
  function pose(time:number,hurt:boolean,draw:number,sneak:number,speed:number){
    material.emissive.setRGB(hurt?.58:0,0,0)
    const swing=.05*Math.sin(time*1.34)
    const tilt=.055+.045*Math.cos(time*1.8)
    const step=Math.sin(time*12)*Math.min(.72,speed*5)
    const raise=Math.min(1,draw*10)
    const stage=draw===0?0:draw<.65?1:draw<.9?2:3
    weapon.visible=stage===0
    head.position.y=32-5*sneak
    chest.position.y=24-5*sneak
    for(const [i,bow] of drawn.entries()){
      bow.visible=stage===i+1
      bow.position.y=22-5*sneak
    }
    for(const [i,arm] of arms.entries()){
      arm.position.y=chest.position.y
      legs[i].rotation.x=(i===0?step:-step)+sneak*.8
    }
    arms[0].rotation.set(T.MathUtils.lerp(-.28+swing,-1.4,raise),.26*raise,-tilt,'YXZ')
    arms[1].rotation.set(T.MathUtils.lerp(-swing,-1.53,raise),-(.65+.67*draw)*raise,tilt,'YXZ')
  }
  function fall(seconds:number){
    model.visible=seconds<.58
    smoke.visible=seconds>=.52&&seconds<1.2
    const t=Math.min(1,seconds/.43)
    model.rotation.z=-Math.PI/2*(.35*t+.65*t*t)
    if(!seconds) return
    weapon.visible=false
    for(const bow of drawn) bow.visible=false
    material.emissive.setRGB(.28+.65*Math.max(0,1-seconds/.2),0,0)
    model.position.y=.44*t+Math.max(0,model.position.y+2.5*seconds-15*seconds**2)
    if(!smoke.visible) return
    smoke.position.copy(model.position)
    smoke.rotation.y=model.rotation.y
    const age=(seconds-.52)/.68
    const spread=Math.sqrt(age)
    for(const {puff,x,y,z,size} of puffs){
      puff.position.set(x+(x-.9)*spread,(y-.5)*.42+spread*(.22+1.5*y),z*(.8+spread))
      puff.scale.setScalar(size*Math.min(1,age*12)*(1-age**2))
    }
  }
  return {model,pose,fall,smoke}
}

export function arrowModel(){
  const b=new Blocks()
  b.box(0,-.018,-.5,.036,.036,.69,0xaf7540)
  for(let i=0;i<4;i++){
    const width=.026*(i+1)
    b.box(0,-width/2,-.02-.04*i,width,width,.04,0x555e70)
  }
  b.box(0,-.06,-.78,.02,.12,.18,0xfff3d2)
  b.box(0,-.01,-.78,.12,.02,.18,0xfff3d2)
  return b.build(false)
}
