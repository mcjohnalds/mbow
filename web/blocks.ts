import * as T from 'three'

export function generator(seed: number) {
  return () => ((seed = Math.imul(seed, 1664525) + 1013904223 | 0) >>> 0) / 4294967296
}

type Surface = 'grass' | 'rock' | 'bark' | 'leaves' | 'plain'
const materials = new Map<Surface, T.MeshLambertMaterial>()

function material(type: Surface) {
  if (materials.has(type)) return materials.get(type)!
  const random = generator(8817)
  const mat = new T.MeshLambertMaterial({ vertexColors: true })
  if (type === 'leaves') {
    mat.alphaTest = .55
    mat.side = T.DoubleSide
  }
  if (type !== 'plain') {
    const n = 16
    const data = new Uint8Array(n * n * 4)
    const grains = Array.from({length:n}, () => random())
    for (let i=0; i<n*n; i++) {
      const x = i%n, y = Math.floor(i/n)
      const v = random()
      let value = 1
      if (type === 'rock') value = (y === 0 || x === 0) ? .68 : (y === 15 || x === 1) ? 1 : .78+.17*v
      if (type === 'bark') value = .4 + .45*grains[x] + .15*v
      if (type === 'grass') value = v < .1 ? .64 : v > .92 ? 1 : .78+.09*v
      if (type === 'leaves') value = v < .21 ? .4 : v > .83 ? 1 : .55+.31*v
      const alpha = type === 'leaves' && random() < .4 ? 0 : 255
      data.set([value*255,value*255,value*255,alpha],i*4)
    }
    const tex = new T.DataTexture(data,n,n)
    tex.wrapS = tex.wrapT = T.RepeatWrapping
    tex.generateMipmaps = true
    tex.minFilter = T.NearestMipmapLinearFilter
    tex.magFilter = T.NearestFilter
    tex.anisotropy = 4
    tex.needsUpdate = true
    mat.map = tex
  }
  materials.set(type,mat)
  return mat
}

class Batch {
  positions: number[] = []
  colors: number[] = []
  uv: number[] = []
  indices: number[] = []
}

export class Blocks {
  batches = new Map<Surface,Batch>()
  box(x:number,y:number,z:number,w:number,h:number,d:number,color:number,type:Surface='plain',visible=63) {
    let b = this.batches.get(type)
    if (!b) this.batches.set(type, b=new Batch())
    const c = new T.Color(color)
    const l=x-w/2,r=x+w/2,f=z+d/2,k=z-d/2,t=y+h
    function face(ax:number,ay:number,az:number,bx:number,by:number,bz:number,cx:number,cy:number,cz:number,u:number,v:number,shade:number) {
      const i = b!.positions.length/3
      b!.positions.push(ax,ay,az,bx,by,bz,cx,cy,cz,ax+cx-bx,ay+cy-by,az+cz-bz)
      b!.uv.push(0,0,u,0,u,v,0,v)
      b!.indices.push(i,i+1,i+2,i,i+2,i+3)
      for(let j=0;j<4;j++) {
        const s = (j<2 && ay<cy && type!=='plain' ? .83 : 1)*shade
        b!.colors.push(c.r*s,c.g*s,c.b*s)
      }
    }
    if(visible & 1) face(l,t,f,r,t,f,r,t,k,w,d,1)
    if(visible & 2) face(l,y,f,r,y,f,r,t,f,w,h,1)
    if(visible & 4) face(r,y,k,l,y,k,l,t,k,w,h,1)
    if(visible & 8) face(l,y,k,l,y,f,l,t,f,d,h,.88)
    if(visible & 16) face(r,y,f,r,y,k,r,t,k,d,h,.88)
    if(visible & 32) face(l,y,k,r,y,k,r,y,f,w,d,.72)
  }
  build(shadows=true) {
    const group = new T.Group()
    for(const [key,b] of this.batches) {
      const g = new T.BufferGeometry()
      g.setIndex(b.indices)
      g.setAttribute('position',new T.Float32BufferAttribute(b.positions,3))
      g.setAttribute('color',new T.Float32BufferAttribute(b.colors,3))
      g.setAttribute('uv',new T.Float32BufferAttribute(b.uv,2))
      g.computeVertexNormals()
      const mesh = new T.Mesh(g,material(key))
      mesh.receiveShadow = mesh.castShadow = shadows
      group.add(mesh)
    }
    this.batches.clear()
    return group
  }
}

export class Grid {
  private cells = new Map<string, {x:number,y:number,z:number,color:number,type:Surface}>()

  set(x:number,y:number,z:number,color:number,type:Surface='plain') {
    if(!Number.isInteger(x)||!Number.isInteger(y)||!Number.isInteger(z)) throw new Error('Expected integer block coordinates')
    this.cells.set(`${x},${y},${z}`, {x,y,z,color,type})
  }

  build(shadows=true) {
    const blocks = new Blocks()
    for(const {x,y,z,color,type} of this.cells.values()) {
      let visible = 0, inner = 0
      const face = (nx:number,ny:number,nz:number,bit:number) => {
        const neighbor = this.cells.get(`${nx},${ny},${nz}`)
        if (!neighbor) visible |= bit
        else if (neighbor.type==='leaves') {
          if(type!=='leaves') visible |= bit
          else if(nx>x || ny>y || nz>z) inner |= bit
        }
      }
      face(x,y+1,z,1)
      face(x,y,z+1,2)
      face(x,y,z-1,4)
      face(x-1,y,z,8)
      face(x+1,y,z,16)
      face(x,y-1,z,32)
      if(visible) blocks.box(x+.5,y,z+.5,1,1,1,color,type,visible)
      if(inner) blocks.box(x+.5,y,z+.5,1,1,1,new T.Color(color).multiplyScalar(.45).getHex(),type,inner)
    }
    return blocks.build(shadows)
  }
}
