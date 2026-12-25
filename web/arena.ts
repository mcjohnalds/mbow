import * as T from 'three'
import { Grid, generator } from './blocks'

export function arena(scene:T.Scene) {
  const world = new Grid()
  const random = generator(333)
  const pick = (colors:number[]) => colors[Math.floor(random()*colors.length)]
  const grass = [0x83bd42,0x89c549,0x80bf44,0x8cc342,0x76b542]
  const stone = [0x909097,0x7e8391,0x797d87,0x90939c]
  const green = [0x286f51,0x347d51,0x438c54]
  const pink = [0xff90bf,0xffaccb,0xffa4cb]

  scene.background = new T.Color(0x80bfff)
  scene.fog = new T.FogExp2(0xb6e0fa,.021)
  scene.add(new T.HemisphereLight(0xfffaff,0xded6ef,1.86))
  const light = new T.DirectionalLight(0xffedcc,2.03)
  light.position.set(-22,32,12)
  light.castShadow = true
  Object.assign(light.shadow.camera,{left:-23,right:23,top:23,bottom:-23,near:1,far:85})
  light.shadow.mapSize.set(2048,2048)
  light.shadow.bias = -.00025
  light.shadow.normalBias = .025
  light.shadow.radius=1.5
  scene.add(light)

  function ground(x:number,z:number) {
    const distance = Math.max(Math.abs(x+.5)-16,Math.abs(z+.5)-20,0)
    return Math.floor((2.1+Math.sin(x*.24)+Math.cos(z*.32))*distance*.14)
  }

  for(let x=-48;x<48;x++) for(let z=-48;z<48;z++){
    const h=ground(x,z)
    for(let y=-1;y<h-1;y++) world.set(x,y,z,0x758092,'rock')
    world.set(x,h-1,z,pick(grass),'grass')
    const dx=Math.abs(x+.5), dz=Math.abs(z+.5)
    if(dx<14 && dz<18 && (dx>12 || dz>16)) world.set(x,0,z,pick(stone),'rock')
  }

  const canopy = generator(741)
  function tree(x:number,z:number,height:number,colors:number[]){
    const base=ground(x,z)
    for(let y=0;y<height;y++) world.set(x,base+y,z,0x643c40,'bark')
    for(let y=height-2;y<=height+1;y++){
      const radius=y<height?2:1
      for(let u=-radius;u<=radius;u++) for(let v=-radius;v<=radius;v++){
        if(y<height && u===0 && v===0) continue
        const color=pick(colors)
        if(Math.abs(u)===radius && Math.abs(v)===radius && (y===height+1 || canopy()<.5)) continue
        world.set(x+u,base+y,z+v,color,'leaves')
      }
    }
  }

  for(let x=-44;x<=44;x+=6) for(let z=-44;z<=44;z+=6){
    if(Math.abs(x)<21 && Math.abs(z)<25) continue
    if(random()<.7) tree(x,z,5+Math.floor(random()*5),green)
  }
  for(const side of [-1,1]){
    const edge=side>0?14:-15
    for(let z=-14;z<14;z++){
      world.set(edge,0,z,0x548e34,'leaves')
      world.set(edge,1,z,0x548e34,'leaves')
    }
    for(const end of [-1,1]){
      tree(edge,end>0?6:-7,7,pink)
      tree(side>0?10:-11,end>0?18:-19,6,pink)
      tree(side>0?15:-16,end>0?14:-15,8,green)
    }
    for(const x of [-6,0,6]) tree(x,side>0?21:-22,6,green)
  }

  scene.add(world.build())

  const clouds=new Grid()
  const span=108
  for(let i=0;i<22;i++){
    const x=Math.floor(random()*span)-span/2, z=Math.floor(random()*108)-54
    const y=23+Math.floor(random()*8)
    const width=6+Math.floor(random()*12)
    for(let u=0;u<width;u++) for(let v=0;v<5;v++) clouds.set(x+u,y,z+v,0xffffff)
  }
  const layer=new T.Group()
  const tile=clouds.build(false)
  for(let i=-3;i<=2;i++){
    const copy=tile.clone()
    copy.position.x=i*span
    layer.add(copy)
  }
  scene.add(layer)
  return (seconds:number)=>{
    layer.position.x=seconds*.35%span
  }
}
