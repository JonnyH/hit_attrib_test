#version 460
#extension GL_EXT_ray_tracing : require

hitAttributeEXT vec2 attribs;

layout(location = 0) rayPayloadInEXT vec4 payload;

void main() {
	// Pass hit attribute values back through payload
	payload.x = attribs.x;
	payload.y = attribs.y;
	payload.z = gl_HitTEXT;
	payload.w = 1.0;
}
