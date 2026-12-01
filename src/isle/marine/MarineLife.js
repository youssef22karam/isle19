// The animals of the sea: schools of reef fish circling over the reefs and through the kelp, and manta rays
// gliding in wide slow rings through the deeper water - the Abyssal Garden's (seakelp, shaders.js W_ANIM), let
// loose in an endless sea.
//
// As with the shoals of the lakes (freshwater/Shoal.js) nothing is simulated: the sea is divided into squares, a
// square may hold a school (or a ray), and every animal finds its own place in the vertex stage from its number
// and the clock. Each asks the terrain how deep the water under it is: they keep between the bed and the surface,
// and are not there at all where the water is too thin or is not the sea. They are lit like everything else under
// water, so the caustics run over their backs.
import { Vector3, InstancedBufferGeometry, Float32BufferAttribute, Mesh } from '../engine/index.js';
import { Material } from '../engine/webgpu.js';
import { LAYERS } from '../core/SceneRenderer.js';
import { hashModule } from '../freshwater/Motes.js';
import { buildFish, buildManta } from './MarineGeometry.js';

function geometryOf( built, count ) {

	const g = new InstancedBufferGeometry();
	g.setAttribute( 'position', new Float32BufferAttribute( built.pos, 3 ) );
	g.setAttribute( 'normal', new Float32BufferAttribute( built.nor, 3 ) );
	g.setAttribute( 'uv', new Float32BufferAttribute( built.uv, 2 ) );
	g.setIndex( Array.from( built.idx ) );
	g.instanceCount = count;
	return g;

}

const SCHOOL_VERTEX = /* wgsl */`
	let slot = v.instance % 9u;
	let fid = f32( v.instance );
	// schools: at most one to a square of sea, a square each way from the eye
	let cell = floor( mat.camPos.xz / mat.pitch ) + vec2f( f32( slot % 3u ), f32( slot / 3u ) ) - 1.0;
	let hs = hash22( cell + 31.0 );
	let home = ( cell + 0.25 + hs * 0.5 ) * mat.pitch;
	let bed = terrainHeightAt( home );
	let inl = terrainInland( home );
	let depth = frame.seaLevel - bed;
	let live = step( 3.5, depth ) * step( hash21( cell + 9.7 ), 0.8 ) * ( 1.0 - step( 0.2, inl.w ) );
	// the school turns a ring about its home, rising and falling three times a turn (the Garden's vsFish)
	let R = 3.5 + hs.x * 5.0;
	let way = select( -1.0, 1.0, hs.y > 0.5 );
	let fh = moteHash3( fid * 0.371 + 5.0 );
	let ta = frame.time * ( 0.16 + 0.12 * hs.y ) * way + hs.x * 40.0 + ( fh.x - 0.5 ) * ( 9.0 / R );
	let ph = hs.y * 17.0;
	let rise = min( depth * 0.12, 0.9 );
	let level = clamp( bed + 1.2 + depth * ( 0.25 + 0.3 * hs.x ), bed + 0.8, frame.seaLevel - 1.2 );
	let P = vec3f( home.x + R * cos( ta ), level + rise * sin( 3.0 * ta + ph ), home.y + R * 0.6 * sin( ta ) );
	let T = normalize( vec3f( -R * sin( ta ), rise * 3.0 * cos( 3.0 * ta + ph ), R * 0.6 * cos( ta ) ) ) * way;
	let S = normalize( cross( vec3f( 0.0, 1.0, 0.0 ), T ) );
	let Up = cross( T, S );
	// each fish keeps its own shifting place in the school
	let spread = min( 1.0, depth * 0.2 );
	let off = S * ( ( fh.y - 0.5 ) * 3.2 + sin( frame.time * 0.6 + fid * 4.0 ) * 0.3 )
		+ Up * ( ( ( fh.z - 0.5 ) * 2.0 + cos( frame.time * 0.5 + fid * 3.1 ) * 0.25 ) * spread );
	let size = ( 0.2 + 0.16 * fh.z ) * ( 0.8 + 0.6 * hs.x ) * live;
	var l = v.position * size;
	// swimming is a wave down the body, widest at the tail
	l.x += sin( frame.time * 9.0 + fid * 5.0 + v.position.z * 5.0 ) * 0.22 * ( 0.25 - v.position.z ) * size;
	v.useWorld = true;
	v.worldPos = P + off + T * l.z + Up * l.y + S * l.x;
	v.worldNormal = normalize( T * v.normal.z + Up * v.normal.y + S * v.normal.x );
	o.vFish = vec4f( v.position.y, hash21( cell + 3.1 ), fh.x, v.position.z );
`;

const SCHOOL_SURFACE = /* wgsl */`
	let f = in.vs.vFish;
	// a school is of one kind: silver-blue, yellow, orange or electric blue; dark along the back, light beneath
	var belly = vec3f( 0.50, 0.68, 0.80 );
	var back = vec3f( 0.10, 0.22, 0.40 );
	if ( f.y > 0.8 ) { belly = vec3f( 0.10, 0.50, 0.95 ); back = vec3f( 0.02, 0.12, 0.50 ); }
	else if ( f.y > 0.55 ) { belly = vec3f( 0.95, 0.45, 0.12 ); back = vec3f( 0.65, 0.14, 0.05 ); }
	else if ( f.y > 0.3 ) { belly = vec3f( 0.95, 0.80, 0.15 ); back = vec3f( 0.70, 0.45, 0.04 ); }
	var alb = mix( belly, back, smoothstep( -0.05, 0.2, f.x ) );
	// now and then a golden one among them
	alb = mix( alb, vec3f( 0.95, 0.8, 0.3 ), step( 0.86, fract( f.z * 7.7 ) ) * 0.6 );
	var n = normalize( in.vs.normal );
	if ( dot( n, in.V ) < 0.0 ) { n = -n; }
	s.albedo = alb * 0.9;
	s.normal = n;
	s.roughness = 0.3;
	s.metalness = 0.25;
`;

const MANTA_VERTEX = /* wgsl */`
	let slot = v.instance % 4u;
	// rays: at most one to a wide square of sea, the four squares nearest the eye
	let cell = floor( mat.camPos.xz / mat.pitch - 0.5 ) + vec2f( f32( slot % 2u ), f32( slot / 2u ) );
	let hs = hash22( cell + 71.0 );
	let home = ( cell + 0.3 + hs * 0.4 ) * mat.pitch;
	let R = 14.0 + 16.0 * hs.x;
	let way = select( -1.0, 1.0, hs.y > 0.5 );
	let t = frame.time;
	let ta = t * ( 0.05 + 0.035 * hs.y ) * way + hs.x * 30.0;
	let ph = hs.y * 6.2831853;
	let flat = vec2f( home.x + R * cos( ta ), home.y + R * 0.75 * sin( ta ) );
	let bed = terrainHeightAt( flat );
	let inl = terrainInland( flat );
	let depth = frame.seaLevel - bed;
	let live = smoothstep( 6.5, 9.5, depth ) * step( hash21( cell + 4.4 ), 0.72 ) * ( 1.0 - step( 0.2, inl.w ) );
	let level = clamp( bed + 4.0 + depth * 0.35 + 1.5 * sin( 2.0 * ta + ph ), bed + 3.0, frame.seaLevel - 2.5 );
	let P = vec3f( flat.x, level, flat.y );
	let T = normalize( vec3f( -R * sin( ta ), 0.6 * cos( 2.0 * ta + ph ), R * 0.75 * cos( ta ) ) ) * way;
	var S = normalize( cross( vec3f( 0.0, 1.0, 0.0 ), T ) );
	var Up = cross( T, S );
	// it banks into its turn
	let bank = -0.28 * way;
	let S2 = S * cos( bank ) + Up * sin( bank );
	Up = Up * cos( bank ) - S * sin( bank );
	S = S2;
	let sz = ( 2.1 + 1.3 * hs.x ) * live;
	// the wings beat as a wave running out from the body to the tips (the Garden's vsManta)
	let u = v.uv.x;
	let au = abs( u );
	let beat = t * 1.25 + ph * 5.0;
	let fp = beat - au * 1.2;
	let amp = 0.36 * pow( au, 1.6 );
	var l = v.position;
	l.y += amp * sin( fp ) - 0.1 * sin( beat );
	let tail = ( 1.0 - smoothstep( -1.9, -0.5, l.z ) ) * step( au, 0.001 );
	l.x += tail * sin( t * 0.8 + l.z * 2.0 ) * 0.12;
	let sl = ( 0.576 * pow( au, 0.6 ) * sin( fp ) - 0.43 * pow( au, 1.6 ) * cos( fp ) ) * sign( u );
	let ln = normalize( vec3f( v.normal.x - sl * v.normal.y, v.normal.y + sl * v.normal.x, v.normal.z ) );
	v.useWorld = true;
	v.worldPos = P + ( S * l.x + Up * l.y + T * l.z ) * sz;
	v.worldNormal = normalize( S * ln.x + Up * ln.y + T * ln.z );
	o.vBody = vec4f( v.position, v.normal.y );
`;

const MANTA_SURFACE = /* wgsl */`
	let op = in.vs.vBody.xyz;
	let au = abs( op.x );
	let top = smoothstep( -0.2, 0.25, in.vs.vBody.w );
	// pale beneath with its gill slits, dark at the wing tips and the trailing edge; slate above with pale shoulders
	let gill = ( 1.0 - smoothstep( 0.0, 0.25, abs( au - 0.13 ) * 8.0 ) ) * smoothstep( 0.04, 0.12, op.z ) * ( 1.0 - smoothstep( 0.26, 0.34, op.z ) ) * smoothstep( 0.2, 0.8, sin( op.z * 110.0 ) );
	var belly = vec3f( 0.60, 0.65, 0.68 ) * ( 1.0 - 0.7 * gill );
	belly = mix( belly, vec3f( 0.10, 0.13, 0.17 ), clamp( smoothstep( 0.45, 0.9, au ) + ( 1.0 - smoothstep( -0.4, -0.1, op.z ) ) * 0.7, 0.0, 1.0 ) );
	var back = vec3f( 0.045, 0.07, 0.11 );
	back = mix( back, vec3f( 0.36, 0.46, 0.52 ), ( 1.0 - smoothstep( 0.0, 0.25, abs( au - 0.26 ) * 3.5 + abs( op.z - 0.12 ) * 5.0 ) ) * 0.8 );
	var n = normalize( in.vs.normal );
	if ( dot( n, in.V ) < 0.0 ) { n = -n; }
	s.albedo = mix( belly, back, top );
	s.normal = n;
	s.roughness = 0.45;
	s.specularIntensity = 0.6;
`;

export class MarineLife {

	// terrain: the TerrainGPU (its module gives the bed's height and the kind of water in the shader).
	// each: fish to a school.
	constructor( { scene, terrain, each = 30 } ) {

		this.meshes = [];
		if ( ! terrain || ! terrain.module ) return;
		const modules = [ hashModule, terrain.module ];
		const make = ( name, built, count, pitch, color, varyings, vertex, surface ) => {

			const material = new Material( {
				name, side: 'double', color, roughness: 0.4, modules,
				uniforms: { camPos: [ 'vec3f', new Vector3() ], pitch: [ 'f32', pitch ] },
				varyings, vertex, surface,
			} );
			const mesh = new Mesh( geometryOf( built, count ), material );
			mesh.name = name;
			mesh.frustumCulled = false;
			mesh.castShadow = false;
			mesh.receiveShadow = true;
			mesh.layers.set( LAYERS.OPAQUE );
			scene.add( mesh );
			this.meshes.push( mesh );
			return material;

		};
		this.school = make( 'MarineSchool', buildFish(), 9 * each, 26, [ 0.2, 0.3, 0.4 ], { vFish: 'vec4f' }, SCHOOL_VERTEX, SCHOOL_SURFACE );
		this.manta = make( 'MarineManta', buildManta(), 4, 90, [ 0.06, 0.09, 0.13 ], { vBody: 'vec4f' }, MANTA_VERTEX, MANTA_SURFACE );

	}

	update( camera ) {

		if ( this.school ) this.school.uniforms.camPos.value.copy( camera.position );
		if ( this.manta ) this.manta.uniforms.camPos.value.copy( camera.position );

	}

}
