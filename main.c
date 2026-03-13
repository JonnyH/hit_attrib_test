/*
 * Standalone test for hitAttributeEXT corruption on AMD.
 *
 * Creates a ray tracing pipeline with enough stages to force RADV's
 * function-call mode (>50 stages) and disable any-hit inlining (>=20
 * ahit+isec stages). Then traces rays at a single procedural AABB and
 * verifies that hitAttributeEXT values written by the intersection shader
 * arrive correctly in both the any-hit and closest-hit shaders.
 *
 */

#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


#define VK_CHECK(x) do { \
	VkResult _r = (x); \
	if (_r != VK_SUCCESS) { \
		fprintf(stderr, "FAIL: %s = %d at %s:%d\n", #x, _r, __FILE__, __LINE__); \
		exit(1); \
	} \
} while (0)

#define ALIGN_UP(x, a) (((x) + (a) - 1) & ~((a) - 1))

#define NUM_RAYS 64

/* Extension function pointers */
static PFN_vkGetBufferDeviceAddressKHR pvkGetBufferDeviceAddressKHR;
static PFN_vkCreateAccelerationStructureKHR pvkCreateAccelerationStructureKHR;
static PFN_vkGetAccelerationStructureBuildSizesKHR pvkGetAccelerationStructureBuildSizesKHR;
static PFN_vkCmdBuildAccelerationStructuresKHR pvkCmdBuildAccelerationStructuresKHR;
static PFN_vkGetAccelerationStructureDeviceAddressKHR pvkGetAccelerationStructureDeviceAddressKHR;
static PFN_vkCreateRayTracingPipelinesKHR pvkCreateRayTracingPipelinesKHR;
static PFN_vkGetRayTracingShaderGroupHandlesKHR pvkGetRayTracingShaderGroupHandlesKHR;
static PFN_vkCmdTraceRaysKHR pvkCmdTraceRaysKHR;

static void load_device_functions(VkDevice dev) {
#define LOAD(name) p##name = (PFN_##name)vkGetDeviceProcAddr(dev, #name)
	LOAD(vkGetBufferDeviceAddressKHR);
	LOAD(vkCreateAccelerationStructureKHR);
	LOAD(vkGetAccelerationStructureBuildSizesKHR);
	LOAD(vkCmdBuildAccelerationStructuresKHR);
	LOAD(vkGetAccelerationStructureDeviceAddressKHR);
	LOAD(vkCreateRayTracingPipelinesKHR);
	LOAD(vkGetRayTracingShaderGroupHandlesKHR);
	LOAD(vkCmdTraceRaysKHR);
#undef LOAD
}

/* ------------------------------------------------------------------ */
/* Helpers                                                            */
/* ------------------------------------------------------------------ */

static uint32_t *load_spirv(const char *path, size_t *out_size) {
	FILE *f = fopen(path, "rb");
	if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
	fseek(f, 0, SEEK_END);
	*out_size = (size_t)ftell(f);
	fseek(f, 0, SEEK_SET);
	uint32_t *data = malloc(*out_size);
	fread(data, 1, *out_size, f);
	fclose(f);
	return data;
}

static uint32_t find_memory_type(VkPhysicalDevice pdev, uint32_t filter, VkMemoryPropertyFlags props) {
	VkPhysicalDeviceMemoryProperties mp;
	vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
		if ((filter & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props)
			return i;
	fprintf(stderr, "No suitable memory type (filter=0x%x props=0x%x)\n", filter, props);
	exit(1);
}

static void create_buffer(VkDevice dev, VkPhysicalDevice pdev, VkDeviceSize size,
			   VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
			   VkBuffer *buf, VkDeviceMemory *mem) {
	VkBufferCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	ci.size = size;
	ci.usage = usage;
	VK_CHECK(vkCreateBuffer(dev, &ci, NULL, buf));

	VkMemoryRequirements reqs;
	vkGetBufferMemoryRequirements(dev, *buf, &reqs);

	VkMemoryAllocateFlagsInfo fi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
	if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
		fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

	VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
	ai.pNext = &fi;
	ai.allocationSize = reqs.size;
	ai.memoryTypeIndex = find_memory_type(pdev, reqs.memoryTypeBits, props);
	VK_CHECK(vkAllocateMemory(dev, &ai, NULL, mem));
	VK_CHECK(vkBindBufferMemory(dev, *buf, *mem, 0));
}

static VkDeviceAddress get_buf_addr(VkDevice dev, VkBuffer buf) {
	VkBufferDeviceAddressInfo info = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
	info.buffer = buf;
	return pvkGetBufferDeviceAddressKHR(dev, &info);
}

static VkShaderModule create_shader_module(VkDevice dev, const char *path) {
	size_t size;
	uint32_t *code = load_spirv(path, &size);
	VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
	ci.codeSize = size;
	ci.pCode = code;
	VkShaderModule mod;
	VK_CHECK(vkCreateShaderModule(dev, &ci, NULL, &mod));
	free(code);
	return mod;
}

static VkCommandBuffer begin_cmd(VkDevice dev, VkCommandPool pool) {
	VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
	ai.commandPool = pool;
	ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	ai.commandBufferCount = 1;
	VkCommandBuffer cb;
	VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cb));
	VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	VK_CHECK(vkBeginCommandBuffer(cb, &bi));
	return cb;
}

static void submit_and_wait(VkDevice dev, VkQueue queue, VkCommandBuffer cb) {
	VK_CHECK(vkEndCommandBuffer(cb));
	VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
	si.commandBufferCount = 1;
	si.pCommandBuffers = &cb;
	VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
	VK_CHECK(vkQueueWaitIdle(queue));
}

/* ------------------------------------------------------------------ */
/* Main                                                               */
/* ------------------------------------------------------------------ */

int main(int argc, char **argv) {
	int small_mode = 0;
	for (int i = 1; i < argc; i++)
		if (strcmp(argv[i], "--small") == 0) small_mode = 1;

	/* Number of dummy procedural groups to add (each adds 2 stages: isec+ahit) */
	int num_dummy_groups = small_mode ? 1 : 25;
	int num_procedural = 1 + num_dummy_groups; /* test group + dummies */
	int num_groups = 2 + num_procedural;       /* raygen + miss + procedural */
	/* Stages: rgen, miss, test(chit+ahit+isec), dummies(ahit+isec each) */
	int num_stages = 5 + num_dummy_groups * 2;

	printf("=== hitAttributeEXT test ===\n");
	printf("Mode: %s (%d stages, %d groups, %d procedural)\n",
	       small_mode ? "SMALL (monolithic)" : "LARGE (function-call)",
	       num_stages, num_groups, num_procedural);
	printf("RADV thresholds: stageCount>50 = function-call, ahit_isec>=20 = no inline\n");
	printf("This test: stageCount=%d, ahit_isec_count=%d\n\n",
	       num_stages, num_procedural * 2);

	/* --- Instance --- */
	VkApplicationInfo app_info = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
	app_info.apiVersion = VK_API_VERSION_1_2;

	VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
	ici.pApplicationInfo = &app_info;
	const char *layers[] = {"VK_LAYER_KHRONOS_validation"};
	ici.enabledLayerCount = 1;
	ici.ppEnabledLayerNames = layers;

	VkInstance instance;
	VK_CHECK(vkCreateInstance(&ici, NULL, &instance));

	/* --- Physical device --- */
	uint32_t pdev_count = 0;
	vkEnumeratePhysicalDevices(instance, &pdev_count, NULL);
	VkPhysicalDevice *pdevs = calloc(pdev_count, sizeof(VkPhysicalDevice));
	vkEnumeratePhysicalDevices(instance, &pdev_count, pdevs);

	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	for (uint32_t i = 0; i < pdev_count; i++) {
		VkPhysicalDeviceProperties props;
		vkGetPhysicalDeviceProperties(pdevs[i], &props);
		/* Prefer discrete GPU */
		if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU || pdev == VK_NULL_HANDLE) {
			pdev = pdevs[i];
			printf("Using: %s\n", props.deviceName);
			if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) break;
		}
	}
	free(pdevs);
	if (pdev == VK_NULL_HANDLE) { fprintf(stderr, "No GPU found\n"); return 1; }

	/* --- Queue family --- */
	uint32_t qf_count = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, NULL);
	VkQueueFamilyProperties *qf_props = calloc(qf_count, sizeof(VkQueueFamilyProperties));
	vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qf_count, qf_props);
	uint32_t queue_family = UINT32_MAX;
	for (uint32_t i = 0; i < qf_count; i++)
		if (qf_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { queue_family = i; break; }
	free(qf_props);
	if (queue_family == UINT32_MAX) { fprintf(stderr, "No compute queue\n"); return 1; }

	/* --- Device --- */
	float priority = 1.0f;
	VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
	qci.queueFamilyIndex = queue_family;
	qci.queueCount = 1;
	qci.pQueuePriorities = &priority;

	const char *dev_exts[] = {
		VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
		VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
		VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
		VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
		VK_KHR_SPIRV_1_4_EXTENSION_NAME,
		VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME,
	};

	VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
	as_features.accelerationStructure = VK_TRUE;

	VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_features = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
	rt_features.pNext = &as_features;
	rt_features.rayTracingPipeline = VK_TRUE;

	VkPhysicalDeviceVulkan12Features vk12_features = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
	vk12_features.pNext = &rt_features;
	vk12_features.bufferDeviceAddress = VK_TRUE;

	VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
	dci.pNext = &vk12_features;
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	dci.enabledExtensionCount = sizeof(dev_exts) / sizeof(dev_exts[0]);
	dci.ppEnabledExtensionNames = dev_exts;

	VkDevice dev;
	VK_CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
	load_device_functions(dev);

	VkQueue queue;
	vkGetDeviceQueue(dev, queue_family, 0, &queue);

	/* --- RT pipeline properties --- */
	VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_props = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
	VkPhysicalDeviceProperties2 props2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
	props2.pNext = &rt_props;
	vkGetPhysicalDeviceProperties2(pdev, &props2);

	printf("RT properties: handleSize=%u, baseAlignment=%u, handleAlignment=%u, maxRecursion=%u\n",
	       rt_props.shaderGroupHandleSize, rt_props.shaderGroupBaseAlignment,
	       rt_props.shaderGroupHandleAlignment, rt_props.maxRayRecursionDepth);

	uint32_t handle_size = rt_props.shaderGroupHandleSize;
	uint32_t base_align = rt_props.shaderGroupBaseAlignment;

	/* --- Command pool --- */
	VkCommandPoolCreateInfo cpci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
	cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	cpci.queueFamilyIndex = queue_family;
	VkCommandPool cmd_pool;
	VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cmd_pool));

	/* --- Descriptor set layout --- */
	VkDescriptorSetLayoutBinding bindings[2] = {
		{0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
		 VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
		 VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR |
		 VK_SHADER_STAGE_MISS_BIT_KHR, NULL},
		{1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
		 VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
		 VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR, NULL},
	};
	VkDescriptorSetLayoutCreateInfo dslci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
	dslci.bindingCount = 2;
	dslci.pBindings = bindings;
	VkDescriptorSetLayout ds_layout;
	VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &ds_layout));

	VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	plci.setLayoutCount = 1;
	plci.pSetLayouts = &ds_layout;
	VkPipelineLayout pipe_layout;
	VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pipe_layout));

	/* --- Shader modules --- */
	VkShaderModule mod_rgen  = create_shader_module(dev, "shaders/test.rgen.spv");
	VkShaderModule mod_rmiss = create_shader_module(dev, "shaders/test.rmiss.spv");
	VkShaderModule mod_rint  = create_shader_module(dev, "shaders/test.rint.spv");
	VkShaderModule mod_rahit = create_shader_module(dev, "shaders/test.rahit.spv");
	VkShaderModule mod_rchit = create_shader_module(dev, "shaders/test.rchit.spv");
	VkShaderModule mod_dummy_rint  = create_shader_module(dev, "shaders/dummy.rint.spv");
	VkShaderModule mod_dummy_rahit = create_shader_module(dev, "shaders/dummy.rahit.spv");

	/* --- RT Pipeline --- */
	VkPipelineShaderStageCreateInfo *stages = calloc(num_stages, sizeof(VkPipelineShaderStageCreateInfo));
	VkRayTracingShaderGroupCreateInfoKHR *groups = calloc(num_groups, sizeof(VkRayTracingShaderGroupCreateInfoKHR));

	/* Init all stages */
	for (int i = 0; i < num_stages; i++) {
		stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[i].pName = "main";
	}
	/* Init all groups */
	for (int i = 0; i < num_groups; i++) {
		groups[i].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
		groups[i].generalShader = VK_SHADER_UNUSED_KHR;
		groups[i].closestHitShader = VK_SHADER_UNUSED_KHR;
		groups[i].anyHitShader = VK_SHADER_UNUSED_KHR;
		groups[i].intersectionShader = VK_SHADER_UNUSED_KHR;
	}

	int s = 0; /* stage index */

	/* Stage 0: RGEN */
	stages[s].stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
	stages[s].module = mod_rgen;
	int rgen_stage = s++;

	/* Stage 1: MISS */
	stages[s].stage = VK_SHADER_STAGE_MISS_BIT_KHR;
	stages[s].module = mod_rmiss;
	int miss_stage = s++;

	/* Stage 2: CHIT (test) */
	stages[s].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
	stages[s].module = mod_rchit;
	int test_chit_stage = s++;

	/* Stage 3: AHIT (test) */
	stages[s].stage = VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
	stages[s].module = mod_rahit;
	int test_ahit_stage = s++;

	/* Stage 4: ISEC (test) */
	stages[s].stage = VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
	stages[s].module = mod_rint;
	int test_isec_stage = s++;

	/* Dummy stages */
	int *dummy_ahit_stages = calloc(num_dummy_groups, sizeof(int));
	int *dummy_isec_stages = calloc(num_dummy_groups, sizeof(int));
	for (int i = 0; i < num_dummy_groups; i++) {
		stages[s].stage = VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
		stages[s].module = mod_dummy_rahit;
		dummy_ahit_stages[i] = s++;

		stages[s].stage = VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
		stages[s].module = mod_dummy_rint;
		dummy_isec_stages[i] = s++;
	}
	if (s != num_stages) { fprintf(stderr, "BUG: s=%d expected %d\n", s, num_stages); return 1; }

	int g = 0; /* group index */

	/* Group 0: GENERAL (raygen) */
	groups[g].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	groups[g].generalShader = rgen_stage;
	g++;

	/* Group 1: GENERAL (miss) */
	groups[g].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	groups[g].generalShader = miss_stage;
	g++;

	/* Group 2: PROCEDURAL (test — chit + ahit + isec) */
	groups[g].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
	groups[g].closestHitShader = test_chit_stage;
	groups[g].anyHitShader = test_ahit_stage;
	groups[g].intersectionShader = test_isec_stage;
	g++;

	/* Groups 3..N: PROCEDURAL (dummy — ahit + isec, no chit) */
	for (int i = 0; i < num_dummy_groups; i++) {
		groups[g].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
		groups[g].anyHitShader = dummy_ahit_stages[i];
		groups[g].intersectionShader = dummy_isec_stages[i];
		g++;
	}
	if (g != num_groups) { fprintf(stderr, "BUG: g=%d expected %d\n", g, num_groups); return 1; }

	VkRayTracingPipelineCreateInfoKHR rpci = {VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
	rpci.stageCount = num_stages;
	rpci.pStages = stages;
	rpci.groupCount = num_groups;
	rpci.pGroups = groups;
	rpci.maxPipelineRayRecursionDepth = 1;
	rpci.layout = pipe_layout;

	VkPipeline pipeline;
	printf("Creating RT pipeline with %d stages, %d groups...\n", num_stages, num_groups);
	VK_CHECK(pvkCreateRayTracingPipelinesKHR(dev, VK_NULL_HANDLE, VK_NULL_HANDLE,
					       1, &rpci, NULL, &pipeline));
	printf("Pipeline created OK\n");

	/* --- Build BLAS (one AABB) --- */
	VkAabbPositionsKHR aabb = {-1, -1, -1, 1, 1, 1};
	VkBuffer aabb_buf; VkDeviceMemory aabb_mem;
	create_buffer(dev, pdev, sizeof(aabb),
		      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
		      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		      &aabb_buf, &aabb_mem);
	void *mapped;
	vkMapMemory(dev, aabb_mem, 0, sizeof(aabb), 0, &mapped);
	memcpy(mapped, &aabb, sizeof(aabb));
	vkUnmapMemory(dev, aabb_mem);

	VkAccelerationStructureGeometryKHR blas_geom = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
	blas_geom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
	blas_geom.flags = 0; /* Non-opaque so any-hit shader runs */
	blas_geom.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
	blas_geom.geometry.aabbs.data.deviceAddress = get_buf_addr(dev, aabb_buf);
	blas_geom.geometry.aabbs.stride = sizeof(VkAabbPositionsKHR);

	VkAccelerationStructureBuildGeometryInfoKHR blas_bi = {
		VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
	blas_bi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
	blas_bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
	blas_bi.geometryCount = 1;
	blas_bi.pGeometries = &blas_geom;

	uint32_t blas_prim_count = 1;
	VkAccelerationStructureBuildSizesInfoKHR blas_sizes = {
		VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
	pvkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
					      &blas_bi, &blas_prim_count, &blas_sizes);

	VkBuffer blas_buf; VkDeviceMemory blas_mem;
	create_buffer(dev, pdev, blas_sizes.accelerationStructureSize,
		      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
		      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &blas_buf, &blas_mem);

	VkAccelerationStructureCreateInfoKHR blas_ci = {
		VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
	blas_ci.buffer = blas_buf;
	blas_ci.size = blas_sizes.accelerationStructureSize;
	blas_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
	VkAccelerationStructureKHR blas;
	VK_CHECK(pvkCreateAccelerationStructureKHR(dev, &blas_ci, NULL, &blas));

	VkBuffer blas_scratch_buf; VkDeviceMemory blas_scratch_mem;
	create_buffer(dev, pdev, blas_sizes.buildScratchSize,
		      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &blas_scratch_buf, &blas_scratch_mem);

	blas_bi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	blas_bi.dstAccelerationStructure = blas;
	blas_bi.scratchData.deviceAddress = get_buf_addr(dev, blas_scratch_buf);

	VkAccelerationStructureBuildRangeInfoKHR blas_range = {1, 0, 0, 0};
	const VkAccelerationStructureBuildRangeInfoKHR *blas_ranges[] = {&blas_range};

	VkCommandBuffer cmd = begin_cmd(dev, cmd_pool);
	pvkCmdBuildAccelerationStructuresKHR(cmd, 1, &blas_bi, blas_ranges);

	/* Barrier between BLAS and TLAS build */
	VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
	mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
	mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			     VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			     0, 1, &mb, 0, NULL, 0, NULL);
	submit_and_wait(dev, queue, cmd);

	/* --- Build TLAS --- */
	VkAccelerationStructureDeviceAddressInfoKHR blas_addr_info = {
		VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
	blas_addr_info.accelerationStructure = blas;
	VkDeviceAddress blas_addr = pvkGetAccelerationStructureDeviceAddressKHR(dev, &blas_addr_info);

	VkAccelerationStructureInstanceKHR tlas_instance = {0};
	/* Identity transform */
	tlas_instance.transform.matrix[0][0] = 1.0f;
	tlas_instance.transform.matrix[1][1] = 1.0f;
	tlas_instance.transform.matrix[2][2] = 1.0f;
	tlas_instance.instanceCustomIndex = 0;
	tlas_instance.mask = 0xFF;
	tlas_instance.instanceShaderBindingTableRecordOffset = 0;
	tlas_instance.flags = 0;
	tlas_instance.accelerationStructureReference = blas_addr;

	VkBuffer inst_buf; VkDeviceMemory inst_mem;
	create_buffer(dev, pdev, sizeof(tlas_instance),
		      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
		      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		      &inst_buf, &inst_mem);
	vkMapMemory(dev, inst_mem, 0, sizeof(tlas_instance), 0, &mapped);
	memcpy(mapped, &tlas_instance, sizeof(tlas_instance));
	vkUnmapMemory(dev, inst_mem);

	VkAccelerationStructureGeometryKHR tlas_geom = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
	tlas_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
	tlas_geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
	tlas_geom.geometry.instances.data.deviceAddress = get_buf_addr(dev, inst_buf);

	VkAccelerationStructureBuildGeometryInfoKHR tlas_bi = {
		VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
	tlas_bi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
	tlas_bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
	tlas_bi.geometryCount = 1;
	tlas_bi.pGeometries = &tlas_geom;

	uint32_t tlas_prim_count = 1;
	VkAccelerationStructureBuildSizesInfoKHR tlas_sizes = {
		VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
	pvkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
					      &tlas_bi, &tlas_prim_count, &tlas_sizes);

	VkBuffer tlas_buf; VkDeviceMemory tlas_mem;
	create_buffer(dev, pdev, tlas_sizes.accelerationStructureSize,
		      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
		      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &tlas_buf, &tlas_mem);

	VkAccelerationStructureCreateInfoKHR tlas_ci = {
		VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
	tlas_ci.buffer = tlas_buf;
	tlas_ci.size = tlas_sizes.accelerationStructureSize;
	tlas_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
	VkAccelerationStructureKHR tlas;
	VK_CHECK(pvkCreateAccelerationStructureKHR(dev, &tlas_ci, NULL, &tlas));

	VkBuffer tlas_scratch_buf; VkDeviceMemory tlas_scratch_mem;
	create_buffer(dev, pdev, tlas_sizes.buildScratchSize,
		      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &tlas_scratch_buf, &tlas_scratch_mem);

	tlas_bi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	tlas_bi.dstAccelerationStructure = tlas;
	tlas_bi.scratchData.deviceAddress = get_buf_addr(dev, tlas_scratch_buf);

	VkAccelerationStructureBuildRangeInfoKHR tlas_range = {1, 0, 0, 0};
	const VkAccelerationStructureBuildRangeInfoKHR *tlas_ranges[] = {&tlas_range};

	cmd = begin_cmd(dev, cmd_pool);
	pvkCmdBuildAccelerationStructuresKHR(cmd, 1, &tlas_bi, tlas_ranges);

	mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
	mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			     VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
			     0, 1, &mb, 0, NULL, 0, NULL);
	submit_and_wait(dev, queue, cmd);

	/* --- Result buffer --- */
	VkDeviceSize result_size = NUM_RAYS * 4 * sizeof(uint32_t);
	VkBuffer result_buf; VkDeviceMemory result_mem;
	create_buffer(dev, pdev, result_size,
		      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		      &result_buf, &result_mem);
	/* Zero-init */
	vkMapMemory(dev, result_mem, 0, result_size, 0, &mapped);
	memset(mapped, 0, result_size);
	vkUnmapMemory(dev, result_mem);

	/* --- Descriptor set --- */
	VkDescriptorPoolSize pool_sizes[] = {
		{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
	};
	VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
	dpci.maxSets = 1;
	dpci.poolSizeCount = 2;
	dpci.pPoolSizes = pool_sizes;
	VkDescriptorPool ds_pool;
	VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &ds_pool));

	VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
	dsai.descriptorPool = ds_pool;
	dsai.descriptorSetCount = 1;
	dsai.pSetLayouts = &ds_layout;
	VkDescriptorSet ds;
	VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

	VkWriteDescriptorSetAccelerationStructureKHR as_write = {
		VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
	as_write.accelerationStructureCount = 1;
	as_write.pAccelerationStructures = &tlas;

	VkDescriptorBufferInfo buf_info = {result_buf, 0, result_size};

	VkWriteDescriptorSet writes[2] = {
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as_write, ds, 0, 0, 1,
		 VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, NULL, NULL, NULL},
		{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 1, 0, 1,
		 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &buf_info, NULL},
	};
	vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);

	/* --- SBT --- */
	uint32_t group_handle_count = num_groups;
	uint32_t handles_size = handle_size * group_handle_count;
	uint8_t *handles = calloc(1, handles_size);
	VK_CHECK(pvkGetRayTracingShaderGroupHandlesKHR(dev, pipeline, 0, group_handle_count, handles_size, handles));

	/* SBT layout: raygen | miss | hit (num_procedural entries) */
	uint32_t raygen_offset = 0;
	uint32_t raygen_stride = handle_size;
	uint32_t raygen_size = handle_size;

	uint32_t miss_offset = ALIGN_UP(raygen_offset + raygen_size, base_align);
	uint32_t miss_stride = handle_size;
	uint32_t miss_size = handle_size;

	uint32_t hit_offset = ALIGN_UP(miss_offset + miss_size, base_align);
	uint32_t hit_stride = handle_size;
	uint32_t hit_size = handle_size * num_procedural;

	uint32_t sbt_total = hit_offset + hit_size;

	VkBuffer sbt_buf; VkDeviceMemory sbt_mem;
	create_buffer(dev, pdev, sbt_total,
		      VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
		      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		      &sbt_buf, &sbt_mem);

	vkMapMemory(dev, sbt_mem, 0, sbt_total, 0, &mapped);
	memset(mapped, 0, sbt_total);
	/* Raygen: group 0 */
	memcpy((uint8_t *)mapped + raygen_offset, handles + 0 * handle_size, handle_size);
	/* Miss: group 1 */
	memcpy((uint8_t *)mapped + miss_offset, handles + 1 * handle_size, handle_size);
	/* Hit: groups 2..N */
	for (int i = 0; i < num_procedural; i++)
		memcpy((uint8_t *)mapped + hit_offset + i * handle_size,
		       handles + (2 + i) * handle_size, handle_size);
	vkUnmapMemory(dev, sbt_mem);
	free(handles);

	VkDeviceAddress sbt_addr = get_buf_addr(dev, sbt_buf);

	VkStridedDeviceAddressRegionKHR raygen_region = {sbt_addr + raygen_offset, raygen_stride, raygen_size};
	VkStridedDeviceAddressRegionKHR miss_region = {sbt_addr + miss_offset, miss_stride, miss_size};
	VkStridedDeviceAddressRegionKHR hit_region = {sbt_addr + hit_offset, hit_stride, hit_size};
	VkStridedDeviceAddressRegionKHR callable_region = {0, 0, 0};

	/* --- Trace rays --- */
	printf("Tracing %d rays...\n", NUM_RAYS);
	cmd = begin_cmd(dev, cmd_pool);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe_layout, 0, 1, &ds, 0, NULL);
	pvkCmdTraceRaysKHR(cmd, &raygen_region, &miss_region, &hit_region, &callable_region, NUM_RAYS, 1, 1);
	submit_and_wait(dev, queue, cmd);

	/* --- Read results --- */
	vkMapMemory(dev, result_mem, 0, result_size, 0, &mapped);
	uint32_t *results = (uint32_t *)mapped;

	int ahit_pass = 0, ahit_fail = 0;
	int chit_pass = 0, chit_fail = 0;
	uint32_t expected_x_bits, expected_y_bits;
	{ float tmp = 42.0f; memcpy(&expected_x_bits, &tmp, 4); }
	{ float tmp = 43.0f; memcpy(&expected_y_bits, &tmp, 4); }

	for (int i = 0; i < NUM_RAYS; i++) {
		uint32_t ahit_x = results[i * 4 + 0];
		uint32_t ahit_y = results[i * 4 + 1];
		uint32_t chit_x = results[i * 4 + 2];
		uint32_t chit_y = results[i * 4 + 3];

		if (ahit_x == expected_x_bits && ahit_y == expected_y_bits)
			ahit_pass++;
		else
			ahit_fail++;

		if (chit_x == expected_x_bits && chit_y == expected_y_bits)
			chit_pass++;
		else
			chit_fail++;
	}

	printf("\n=== RESULTS ===\n");
	printf("any-hit:     %d/%d PASS", ahit_pass, NUM_RAYS);
	if (ahit_fail) printf(" *** %d FAIL ***", ahit_fail);
	printf("\n");
	printf("closest-hit: %d/%d PASS", chit_pass, NUM_RAYS);
	if (chit_fail) printf(" *** %d FAIL ***", chit_fail);
	printf("\n\n");

	/* Print first few results for debugging */
	int show = NUM_RAYS < 8 ? NUM_RAYS : 8;
	printf("First %d rays (raw uint32 values, expected x=0x%08x y=0x%08x):\n", show, expected_x_bits, expected_y_bits);
	for (int i = 0; i < show; i++) {
		float ax = *(float *)&results[i * 4 + 0];
		float ay = *(float *)&results[i * 4 + 1];
		float cx = *(float *)&results[i * 4 + 2];
		float cy = *(float *)&results[i * 4 + 3];
		printf("  ray[%d]: ahit=(%.1f, %.1f) chit=(%.1f, %.1f) %s\n",
		       i, ax, ay, cx, cy,
		       (results[i*4+0] == expected_x_bits && results[i*4+1] == expected_y_bits &&
			results[i*4+2] == expected_x_bits && results[i*4+3] == expected_y_bits) ? "OK" : "FAIL");
	}

	vkUnmapMemory(dev, result_mem);

	if (ahit_fail == 0 && chit_fail == 0) {
		printf("\nPASS: hitAttributeEXT values received correctly in all shaders.\n");
		return 0;
	} else {
		printf("\nFAIL: hitAttributeEXT corruption detected!\n");
		return 1;
	}
}
