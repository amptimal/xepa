// The Rust session owns one queue and its buffers. No host borrow may
// overlap an encoded command. All return paths drain submitted work.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
// A process may link Xepa and also load its C or Python library.
// Keep the session local to this image without registering an Objective-C class.
static id<MTLDevice> gpu;
static NSDictionary<NSString *, id<MTLComputePipelineState>> *programs;
void *xepa_metal_open(const char *source, size_t length) {
 @autoreleasepool {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu || !gpu.hasUnifiedMemory) return;
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSString *code = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
        id<MTLLibrary> lib = [gpu newLibraryWithSource:code options:opts error:&err];
        if (!lib) { NSLog(@"Xepa Metal library %@",err); return; }
        NSMutableDictionary *dict = [NSMutableDictionary dictionary];
        for (NSString *name in lib.functionNames) {
            id<MTLComputePipelineState> p = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            if (!p || p.maxTotalThreadsPerThreadgroup < 128) { NSLog(@"Xepa Metal pipeline %@",err);return; }
            dict[name] = p;
        }
        programs = [dict copy];
    });
    if (!programs) return NULL;
    id<MTLCommandQueue> queue = [gpu newCommandQueue];
    if (!queue) return NULL;
    NSDictionary *ctx = @{@"queue": queue, @"data": [NSMutableArray array]};
    return (__bridge_retained void *)ctx;
 }
}
void xepa_metal_free(void *ptr) { @autoreleasepool { (void)CFBridgingRelease(ptr); } }
void *xepa_metal_alloc(void *ptr, size_t bytes) {
 @autoreleasepool {
    NSDictionary *ctx = (__bridge NSDictionary *)ptr;
    NSMutableArray<id<MTLBuffer>> *data = ctx[@"data"];
    if (!bytes || bytes > gpu.maxBufferLength) return NULL;
    id<MTLBuffer> b=[gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) return NULL;
    [data addObject:b];
    return b.contents;
 }
}
typedef struct { const char *name; uint32_t threads, count, slots[16], params[8]; } Launch;
int xepa_metal_run(void *ptr, const Launch *jobs, size_t n) {
 @autoreleasepool {
    NSDictionary *ctx = (__bridge NSDictionary *)ptr;
    NSMutableArray<id<MTLBuffer>> *data = ctx[@"data"];
    id<MTLCommandQueue> queue = ctx[@"queue"];
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    if (!enc) return 0;
    for (size_t i=0;i<n;i++) {
        const Launch *j=&jobs[i];
        id<MTLComputePipelineState> p=programs[[NSString stringWithUTF8String:j->name]];
        if (!p) { [enc endEncoding]; return 0; }
        [enc setComputePipelineState:p];
        for (unsigned k=0;k<j->count;k++) [enc setBuffer:data[j->slots[k]] offset:0 atIndex:k];
        [enc setBytes:j->params length:sizeof(j->params) atIndex:j->count];
        [enc dispatchThreads:MTLSizeMake(j->threads,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    return cmd.status==MTLCommandBufferStatusCompleted;
 }
}
