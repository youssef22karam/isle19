// How the growth of the sea is drawn: one material for the kelp, the weeds of the bed, the corals and the sponges,
// lit by the scene's own lighting - so all of it takes the sun as the water column leaves it, the caustics the
// waves above throw down, and the colour of the depth, exactly as the sand beside it does
// (ocean/UnderwaterLighting.js), and the water between it and the eye is the island's own (freshwater/UnderwaterView.js).
//
// The motion and the look are the Abyssal Garden's (seakelp, source/src/shaders.js W_LEAF), re-cut for baked models:
//
//   sway      a whole column leans with the water: an offset that grows with the height above the bed (its `sway`),
//             the same for every segment of a column, so stacked segments stay joined
//   leaves    each blade waves along its own normal, more toward its tip, at its own phase
//   specks    the gold and green lights adrift in the kelp: four corners at one point, opened toward the eye, never
//             smaller than a pixel or two, twinkling slowly; they give light of their own
//   blades    dark down the middle and at the stalk, veined close up, glowing warm when the sun is behind them;
//             in a violet grotto they turn purple and iridescent
//   colonies  corals and sponges: mottled, shaded into their folds and throats, corals paler at their growing tips
//
// Levels of detail hand over exactly as the land plants do (flora/FloraMaterial.js): plant by plant, through
// complementary screen-doors, each a little sooner or later than its neighbours; what is thinned out of the far
// water grows back one by one; whatever is at the end of its range has shrunk into the bed first.
import { Vector2, Vector3 } from '../engine/index.js';
import { ShaderModule, UniformBlock, Material, commonModule } from '../engine/webgpu.js';

const MARINE_WGSL = /* wgsl */`
fn marineQuat( q: vec4f, v: vec3f ) -> vec3f {
	let t = 2.0 * cross( q.xyz, v );
	return v + q.w * t + cross( q.xyz, t );
}
fn marineBayer4( pixel: vec2f ) -> f32 {
	let p = vec2u( pixel );
	let x0 = p.x & 1u; let x1 = ( p.x >> 1u ) & 1u;
	let y0 = p.y & 1u; let y1 = ( p.y >> 1u ) & 1u;
	let v = ( ( x0 ^ y0 ) << 3u ) | ( y0 << 2u ) | ( ( x1 ^ y1 ) << 1u ) | y1;
	return ( f32( v ) + 0.5 ) / 16.0;
}
fn marineHs( x: f32 ) -> f32 { return fract( sin( x * 127.1 ) * 43758.5453 ); }
// the Garden's sway: how far the water carries a plant rooted at p (virtual xz) at height h above the bed
fn marineSway( p: vec2f, h: f32, t: f32 ) -> vec2f {
	let ph = dot( p, vec2f( 0.031, 0.017 ) );
	let a = 0.024 * pow( max( h, 0.0 ), 1.25 );
	return a * ( vec2f( sin( t * 0.5 + ph + h * 0.09 ), cos( t * 0.37 + ph * 1.3 + h * 0.07 ) )
		+ 0.35 * vec2f( sin( t * 1.3 + ph * 3.0 + h * 0.3 ), cos( t * 1.1 + ph * 2.0 + h * 0.23 ) ) );
}
// the lights of the specks: gold, green, cyan, pink
fn marinePal( h: f32 ) -> vec3f {
	if ( h < 0.3 ) { return vec3f( 1.0, 0.62, 0.08 ); }
	if ( h < 0.6 ) { return vec3f( 0.12, 1.0, 0.22 ); }
	if ( h < 0.8 ) { return vec3f( 0.2, 0.85, 1.0 ); }
	return vec3f( 1.0, 0.3, 0.8 );
}
`;

const MARINE_VERTEX = /* wgsl */`
	let root = v.aRoot.xyz;
	// (a negative scale: sent down from a nearer level whose budget was full - drawn whole, whatever its distance)
	let forced = v.aRoot.w < 0.0;
	let sc0 = abs( v.aRoot.w );
	let tint = v.aTint;
	let dist = distance( marine.eye.xz, root.xz );
	let fadeFar = draw.params.y;
	// two random numbers of the plant's own (every segment of a kelp column has the same two)
	let rnd = fract( dot( v.aQuat, vec4f( 17.13, 31.71, 47.37, 61.93 ) ) + tint.g * 91.17 + tint.r * 37.7 );
	let rnd2 = fract( rnd * 7.31 + tint.r * 53.9 + tint.b * 11.3 );
	let keep = ( 1.0 - draw.params2.w * smoothstep( fadeFar * 0.45, fadeFar, dist ) ) * 1.08;
	let fade = ( 1.0 - smoothstep( fadeFar * 0.8, fadeFar, dist ) ) * smoothstep( rnd, rnd + 0.08, keep );
	// the hand-over between levels of detail (Marine.js routes with the same numbers)
	let jd = dist * ( 0.92 + 0.16 * rnd2 );
	let lodIn = draw.params.w;
	let lodOut = draw.params2.x;
	var lod = vec2f( 1.0 );
	if ( lodIn > 0.0 && ! forced ) {
		let w = max( 2.0, lodIn * draw.params2.y );
		lod.x = smoothstep( lodIn - w, lodIn + w, jd );
	}
	if ( lodOut < 90000.0 ) {
		let w = max( 2.0, lodOut * draw.params2.y );
		lod.y = 1.0 - smoothstep( lodOut - w, lodOut + w, jd );
	}
	o.vLod = lod;
	o.vCol = vec3f( 0.0 );
	o.vMisc = vec4f( 0.0 );
	o.vGlow = vec3f( 0.0 );
	if ( fade <= 0.002 || min( lod.x, lod.y ) <= 0.002 ) {
		v.useWorld = true;
		v.worldPos = vec3f( root.x, -9999.0, root.z );
		v.worldNormal = vec3f( 0.0, 1.0, 0.0 );
		return;
	}
	let kind = v.aData.z;
	let hA = tint.w;                 // a kelp segment: how high above the bed it begins
	let sc = sc0 * fade;
	let base = vec3f( root.x, root.y - hA * ( 1.0 - fade ), root.z );
	var wp = base + marineQuat( v.aQuat, v.position * sc );
	var N = normalize( marineQuat( v.aQuat, v.normal ) );
	let t = frame.time;
	var col = v.color.rgb;
	var glow = vec3f( 0.0 );
	var misc = vec4f( kind, dist, 0.0, 0.0 );
	if ( kind > 0.5 ) {
		// a plant: its tint is ( warmth, brightness, how far into a violet grotto it stands )
		let zone = tint.b;
		col = col * vec3f( tint.r, tint.g, 0.5 * ( tint.r + tint.g ) );
		col = mix( col, vec3f( col.g * 0.55, col.r * 0.45, col.g * 0.95 ) * 1.25, zone );
		let h = max( hA * fade + ( wp.y - base.y ), 0.0 );
		let sw = marineSway( root.xz + marine.offset, h, t ) * marine.swayK;
		if ( kind > 2.5 ) {
			// a speck of light, adrift: opened toward the eye, never smaller than a pixel or two
			let seed = v.aData.y;
			let c = wp + vec3f( sw.x, 0.0, sw.y ) + 0.1 * vec3f( sin( t * 0.7 + seed * 50.0 ), sin( t * 0.9 + seed * 70.0 ), cos( t * 0.8 + seed * 90.0 ) );
			let toEye = frame.cameraPos - c;
			let d = max( length( toEye ), 0.001 );
			let f = toEye / d;
			let right = normalize( cross( vec3f( 0.0, 1.0, 0.0 ), f ) + vec3f( 0.00001, 0.0, 0.0 ) );
			let up = cross( f, right );
			let size = v.aData.x * sc0;
			let sz = min( max( size, d * 0.0026 ), d * 0.0045 ) * ( 1.0 - smoothstep( 34.0, 50.0, d ) ) * fade;
			wp = c + ( right * v.uv.x + up * v.uv.y ) * sz;
			N = f;
			let tw = pow( 0.5 + 0.5 * sin( t * ( 0.35 + 0.9 * marineHs( seed ) ) + seed * 100.0 ), 4.0 );
			let e = size / max( sz, 0.0001 );
			let hue = mix( v.aData.w, fract( v.aData.w * 1.6 + 0.2 ), zone );
			glow = marinePal( hue ) * ( 0.12 + tw * 1.7 ) * clamp( e * e * 4.0, 0.15, 1.0 ) * smoothstep( 0.4, 1.5, d );
		} else {
			if ( kind < 1.5 ) {
				// a blade waves along its own normal, more toward its tip (the amplitude is baked along it)
				let ph = v.aData.y;
				wp += N * ( ( sin( ph + t * 1.1 ) + 0.6 * sin( ph * 0.37 + t * 0.8 ) ) * v.aData.x * sc );
			}
			wp.x += sw.x;
			wp.z += sw.y;
			misc.z = zone;
			misc.w = v.aData.w;
			glow = vec3f( v.aData.y, 0.0, 0.0 );
		}
	} else {
		// a colony: its colour is its tint
		col = tint.rgb;
		misc.z = v.uv.x;
	}
	v.useWorld = true;
	v.worldPos = wp;
	v.worldNormal = N;
	o.vCol = col;
	o.vMisc = misc;
	o.vGlow = glow;
`;

const MARINE_SURFACE = /* wgsl */`
	let kind = in.vs.vMisc.x;
	let dist = in.vs.vMisc.y;
	var alpha = 1.0;
	// the hand-over between two levels of detail: this one through its share of the screen-door, the other through the rest
	let lod = in.vs.vLod;
	if ( lod.x < 0.999 || lod.y < 0.999 ) {
		let door = marineBayer4( in.pixel );
		if ( ( lod.x < 0.999 && door >= lod.x ) || ( lod.y < 0.999 && door < 1.0 - lod.y ) ) { alpha = 0.0; }
	}
	var n = normalize( in.vs.normal );
	if ( dot( n, in.V ) < 0.0 ) { n = -n; }
	// how bright the day is, for the things that give light of their own
	let day = dot( frame.sunColor, vec3f( 0.25, 0.5, 0.25 ) ) * 0.3 + dot( frame.skyIrradiance, vec3f( 0.33 ) );
	let col = in.vs.vCol;
	if ( kind > 2.5 ) {
		let r = dot( in.uv, in.uv );
		if ( r > 1.0 ) { alpha = 0.0; }
		s.albedo = vec3f( 0.0 );
		s.emissive = in.vs.vGlow * exp( -r * 3.5 ) * day * marine.glow;
		s.roughness = 1.0;
		s.specularIntensity = 0.0;
	} else if ( kind > 0.5 ) {
		let u = in.uv.x;
		let w = in.uv.y;
		let leaf = kind < 1.5;
		var alb = col;
		if ( leaf ) {
			// dark down the middle and at the stalk, veined close up
			alb = alb * ( 0.72 + 0.28 * smoothstep( 0.0, 0.25, abs( u ) ) ) * mix( 0.5, 1.12, w ) * ( 0.58 + 0.42 * smoothstep( 0.0, 0.13, abs( u ) ) );
			let veins = smoothstep( 0.6, 1.0, sin( w * 40.0 - abs( u ) * 7.0 + in.vs.vGlow.x * 3.0 ) );
			alb = alb * ( 1.0 - 0.4 * ( 1.0 - smoothstep( 6.0, 26.0, dist ) ) * veins );
			// the violet grottos: an oily play of colour at grazing angles
			let zone = in.vs.vMisc.z;
			let ndv = clamp( dot( n, in.V ), 0.0, 1.0 );
			let ir = 0.5 + 0.5 * cos( 6.2831853 * ( vec3f( 0.0, 0.33, 0.67 ) + ndv * 1.1 + w * 0.5 + 0.55 ) );
			alb = mix( alb, alb * 0.5 + ir * vec3f( 0.15, 0.13, 0.30 ) * 0.4, zone * ( 1.0 - ndv ) * 0.8 );
			// a blade against the mask turns to mist, not a wall
			let camDist = distance( in.P, frame.cameraPos );
			if ( camDist < 1.3 ) {
				let nearFade = smoothstep( 0.3, 1.25, camDist );
				if ( nearFade <= 0.01 || marineBayer4( in.pixel ) >= nearFade ) { alpha = 0.0; }
			}
		}
		alb = alb * marine.gain;
		s.albedo = alb;
		s.roughness = select( 0.6, 0.42, leaf );
		s.specularIntensity = 0.8;
		// light through the blade comes out warmer: the gold of kelp seen against the sun
		s.translucency = alb * vec3f( 1.5, 1.4, 0.75 ) * select( 0.1, 0.34, leaf );
		s.emissive = alb * in.vs.vMisc.w * day * 1.5;
		s.ao = mix( 0.72, 1.0, w );
	} else {
		let ao = in.uv.y;
		let coral = in.vs.vMisc.z;
		let m = sin( in.P.x * 9.1 + in.P.y * 7.3 ) * sin( in.P.z * 8.3 - in.P.y * 5.1 );
		var alb = col * ( 0.45 + 0.75 * ao * ao ) * ( 0.88 + 0.2 * m );
		alb = mix( alb, mix( alb, vec3f( 1.0, 0.8, 0.66 ), 0.5 ), smoothstep( 0.8, 1.0, ao ) * 0.7 * coral ) * 0.85;
		s.albedo = alb;
		s.roughness = 0.8;
		s.specularIntensity = 0.35;
		// corals fluoresce: they keep their colour where the water has taken the red out of the sunlight
		s.emissive = alb * mix( 0.05, 0.14, coral ) * day;
		s.ao = mix( 0.5, 1.0, ao );
	}
	s.normal = n;
	s.alpha = alpha;
`;

export function createMarineMaterial() {

	const params = new UniformBlock( 'MarineParams', {
		eye: [ 'vec3f', new Vector3() ], // the main camera
		gain: [ 'f32', 1 ], // the brightness of the plants (their colours are brought into range in MarineGeometry.js)
		offset: [ 'vec2f', new Vector2() ], // the floating origin (mod 8192): the sway runs in virtual coordinates
		glow: [ 'f32', 0.75 ], // the light of the specks
		swayK: [ 'f32', 1 ],
	}, { label: 'marine' } );
	const module = new ShaderModule( { name: 'marineShared', deps: [ commonModule ], uniforms: params, uniformName: 'marine', code: MARINE_WGSL } );
	const material = new Material( {
		name: 'MarineGrowth',
		side: 'double',
		vertexColors: true,
		roughness: 0.6,
		alphaTest: 0.5,
		modules: [ module ],
		attributes: { aData: 'vec4f', aRoot: 'vec4f', aQuat: 'vec4f', aTint: 'vec4f' },
		varyings: { vCol: 'vec3f', vMisc: 'vec4f', vLod: 'vec2f', vGlow: 'vec3f' },
		vertex: MARINE_VERTEX,
		surface: MARINE_SURFACE,
	} );
	return { params, module, material };

}
