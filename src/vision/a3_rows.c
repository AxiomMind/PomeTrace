/* Private salvage only. Emit completed RGB rows until the first libjpeg warning.
 * Build with cc -O2 a3_rows.c -ljpeg -o a3_rows. No error concealment. */
#include <stdio.h>
#include <stdlib.h>
#include <jpeglib.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static void stop(j_common_ptr c) {
    (*c->err->output_message)(c);
    exit(2);
}

static void strict(j_common_ptr c, int level) {
    if (level < 0) stop(c);
}

int main(void) {
    struct jpeg_decompress_struct c;
    struct jpeg_error_mgr errors;
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) < 0 ||
        _setmode(_fileno(stdout), _O_BINARY) < 0) return 1;
#endif
    c.err = jpeg_std_error(&errors);
    errors.error_exit = stop;
    errors.emit_message = strict;
    jpeg_create_decompress(&c);
    jpeg_stdio_src(&c, stdin);
    if (jpeg_read_header(&c, TRUE) != JPEG_HEADER_OK || c.progressive_mode ||
        c.image_width > 8192 || c.image_height > 8192 || c.data_precision != 8 ||
        sizeof(JSAMPLE) != 1) return 1;
    c.out_color_space = JCS_RGB;
    if (!jpeg_start_decompress(&c) || c.output_components != 3) return 1;
    size_t width = c.output_width * 3;
    JSAMPARRAY row = (*c.mem->alloc_sarray)((j_common_ptr)&c, JPOOL_IMAGE, width, 1);
    printf("%u %u\n", (unsigned)c.output_width, (unsigned)c.output_height);
    while (c.output_scanline < c.output_height) {
        if (jpeg_read_scanlines(&c, row, 1) != 1 || fwrite(row[0], 1, width, stdout) != width)
            return 1;
    }
    jpeg_finish_decompress(&c);
    jpeg_destroy_decompress(&c);
    return fflush(stdout) != 0;
}
