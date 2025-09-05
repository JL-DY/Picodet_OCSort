#include <iostream>
#include "transcode.h"

/*
这个文件是对transcode.cpp解码的整理,原始的transcode.cpp是可以跑通的,这个目前也调通了
 */
int main(int argc, char *argv[]){
    if (argc < 3) {
		fprintf(stderr, "Usage: %s <device type> <input file>\n", argv[0]);
		return -1;
	}

    transcode::decode ffmpeg_decode = transcode::decode();
    if(ffmpeg_decode.decode_init(argv[1], argv[2])!=0)
		fprintf(stderr, "decode_init failed");
    while (ffmpeg_decode.ret >= 0) {
		auto start = std::chrono::steady_clock::now();
		//读取视频原始数据包到packet,一帧一帧的读
		if ((ffmpeg_decode.ret = av_read_frame(ffmpeg_decode.input_ctx, &ffmpeg_decode.packet)) < 0)
			break;

		if (ffmpeg_decode.video_stream == ffmpeg_decode.packet.stream_index)
			ffmpeg_decode.ret = ffmpeg_decode.start_decode();
		av_packet_unref(&ffmpeg_decode.packet);

		auto end = std::chrono::steady_clock::now();
        auto tt = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "time =" << tt.count() << "ms" << std::endl;
	}

	/* flush the decoder */
	ffmpeg_decode.packet.data = NULL;
	ffmpeg_decode.packet.size = 0;
	ffmpeg_decode.ret = ffmpeg_decode.start_decode();
	av_packet_unref(&ffmpeg_decode.packet);
}