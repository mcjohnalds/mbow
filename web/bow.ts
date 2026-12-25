import * as T from 'three'
import { Blocks, Grid } from './blocks'

const limbs = [
  [0,-1,-2,-3,-4,-4,-5,-5,-5,-5,-5,-4,-4],
  [0,-1,-2,-3,-4,-4,-4,-4,-4,-4,-3,-3,-3],
  [0,-1,-2,-2,-2,-3,-3,-3,-3,-3,-2,-2,-2],
  [0,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,0,0],
]

export function bowModel(stage=0) {
  const grid = new Grid()
  const edge = 0x281a12
  const wood = [0x573325,0x75402b,0x925524,0xd9a457,0xb87b36,0xb57935,0xce9241,0xbf7f36,0xbb7836,0xe0aa60,0x80502d,0x63432e,0x39241b]
  const limb=limbs[stage]
  const tip=limb[12]
  const endX=(12+tip)/Math.SQRT2
  const endY=(12-tip)/Math.SQRT2
  const nock=[endX,8,11.5,14.5][stage]
  for(const border of [true,false]){
    for(let i=0;i<limb.length;i++){
      const x=limb[i]
      for(const flip of [false,true]){
        const pixel=(a:number,b:number,color:number)=>grid.set(flip?b:a,flip?a:b,0,color)
        if(border){
          pixel(x-1,i,edge)
          pixel(x+1,i,edge)
          pixel(x,i-1,edge)
          if(i<12) pixel(x,i+1,edge)
        }else{
          pixel(x,i,wood[i])
          if(x!==limb[i-1] && i>0) pixel(limb[i-1],i,0x70421f)
        }
      }
    }
  }
  const mesh=grid.build()
  mesh.position.set(-.5,-.5,-.5)
  const diagonal=new T.Group()
  diagonal.rotation.z=-Math.PI/4
  diagonal.add(mesh)
  const bow=new T.Group()
  bow.add(diagonal)
  for(const sign of [-1,1]){
    const length=Math.hypot(nock-endX,endY)
    const string=new Blocks()
    string.box(0,-length/2,0,.34,length,.28,0x8e8273)
    string.box(-.05,-length/2,.15,.22,length,.06,0xded7c4)
    const line=string.build()
    line.rotation.z=sign*Math.atan2(nock-endX,endY)
    line.position.set((endX+nock)/2,sign*endY/2,0)
    bow.add(line)
  }
  if(stage){
    const shaft=new Blocks()
    shaft.box(-10,-.4,0,16,.8,.54,0x513121)
    shaft.box(-10,.03,.29,16,.36,.08,0xe1b46f)
    shaft.box(-1,-.6,0,2,1.2,.8,0xe2ddc9)
    shaft.box(-2,-.7,0,.5,1.4,.9,0x8d826f)
    for(let i=0;i<4;i++){
      const width=.6*(i+1)
      const x=-18-(3.5-i)*1.1
      shaft.box(x,-width/2,0,1.1,width,width*.35,0x392d2b)
      shaft.box(x,-width/2+.2,width*.175,1.1,width-.4,.12,i===3?0x888c87:0xd9d7c8)
    }
    const arrow=shaft.build()
    arrow.rotation.set(0,Math.atan(.65/nock),0)
    arrow.position.set(nock,0,0)
    bow.add(arrow)
  }
  return bow
}

export function createBow() {
  const scene=new T.Scene()
  const camera=new T.PerspectiveCamera(60,1,.1,80)
  scene.add(new T.HemisphereLight(0xffffff,0xffe7d8,2.4))
  const sun=new T.DirectionalLight(0xfff1db,1.75)
  sun.position.set(-3,6,4)
  scene.add(sun)
  const models=limbs.map((_,stage)=>bowModel(stage))
  scene.add(...models)
  return (renderer:T.WebGLRenderer,aspect:number,heldTicks:number,sway:number,rise:number) => {
    camera.aspect=aspect
    camera.updateProjectionMatrix()
    const stage=heldTicks<=0?0:heldTicks<13?1:heldTicks<18?2:3
    const raised=T.MathUtils.smoothstep(heldTicks,0,2)
    const draw=Math.min(1,heldTicks/20)
    const power=draw*(2+draw)/3
    const shake=Math.max(0,power-.1)*Math.sin(heldTicks*1.3)*.12
    for(const [i,model] of models.entries()) model.visible=i===stage
    const bow=models[stage]
    const distance=(27-8.5*raised+power)*Math.max(1,1.42/aspect)
    bow.position.set(17-7.4*raised-sway*4,-8.6+6*raised-rise*6+shake,-distance)
    bow.rotation.set(.32-.33*raised,-.65-raised,-.06-.06*raised-sway*.25,'ZXY')
    renderer.clearDepth()
    renderer.render(scene,camera)
  }
}
