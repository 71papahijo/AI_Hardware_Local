#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <linux/gpio.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

/* IceZero configuration header, BCM GPIO numbering. */
enum { SELECT = 1, CLOCK = 2, MOSI = 4, RESET = 8, MISO = 16, DONE = 32 };
enum { PAGE = 256, SECTOR = 65536, CAPACITY = 8 * 1024 * 1024 };
static int lines = -1;

static void fail(const char *message)
{
    perror(message);
    exit(EXIT_FAILURE);
}

static void pause_ms(void)
{
    struct timespec remaining = {0, 1000000L};
    while (nanosleep(&remaining, &remaining) < 0) {
        if (errno != EINTR)
            fail("nanosleep");
    }
}

static void output(uint64_t mask, uint64_t bits)
{
    struct gpio_v2_line_values values = {.mask = mask, .bits = bits};
    if (ioctl(lines, GPIO_V2_LINE_SET_VALUES_IOCTL, &values) < 0)
        fail("write configuration GPIO");
}

static int input(uint64_t mask)
{
    struct gpio_v2_line_values values = {.mask = mask};
    if (ioctl(lines, GPIO_V2_LINE_GET_VALUES_IOCTL, &values) < 0)
        fail("read configuration GPIO");
    return (values.bits & mask) != 0;
}

static unsigned transfer(unsigned byte, int read_back)
{
    unsigned received = 0;
    for (unsigned bit = 0x80; bit; bit >>= 1) {
        output(MOSI | CLOCK, byte & bit ? MOSI : 0);
        output(CLOCK, CLOCK);
        received <<= 1;
        if (read_back)
            received |= (unsigned)input(MISO);
        output(CLOCK, 0);
    }
    return received;
}

static void begin(unsigned command)
{
    output(SELECT, 0);
    transfer(command, 0);
}

static void end(void)
{
    output(SELECT, SELECT);
}

static void address_bytes(unsigned address)
{
    transfer(address >> 16, 0);
    transfer(address >> 8, 0);
    transfer(address, 0);
}

static void write_enable(void)
{
    begin(0x06);
    end();
}

static void wait_ready(void)
{
    struct timespec start, now;
    if (clock_gettime(CLOCK_MONOTONIC, &start) < 0)
        fail("clock_gettime");
    do {
        begin(0x05);
        unsigned status = transfer(0, 1);
        end();
        if (!(status & 1))
            return;
        pause_ms();
        if (clock_gettime(CLOCK_MONOTONIC, &now) < 0)
            fail("clock_gettime");
    } while (now.tv_sec - start.tv_sec < 30);
    fputs("Flash operation timed out.\n", stderr);
    exit(EXIT_FAILURE);
}

static void request_gpio(const char *chip_path)
{
    int chip = open(chip_path, O_RDONLY | O_CLOEXEC);
    if (chip < 0)
        fail(chip_path);
    struct gpio_v2_line_request request = {
        .offsets = {12, 16, 13, 26, 6, 5},
        .consumer = "smallvta-icezprog",
        .num_lines = 6,
        .config = {
            .flags = GPIO_V2_LINE_FLAG_INPUT,
            .num_attrs = 2,
            .attrs = {
                {.attr = {.id = GPIO_V2_LINE_ATTR_ID_FLAGS,
                          .flags = GPIO_V2_LINE_FLAG_OUTPUT}, .mask = 15},
                {.attr = {.id = GPIO_V2_LINE_ATTR_ID_OUTPUT_VALUES,
                          .values = SELECT}, .mask = 15},
            },
        },
    };
    if (ioctl(chip, GPIO_V2_GET_LINE_IOCTL, &request) < 0)
        fail("request IceZero GPIO lines");
    lines = request.fd;
    close(chip);
}

static unsigned load_image(const char *path, unsigned char *image)
{
    FILE *file = fopen(path, "rb");
    if (!file)
        fail(path);
    size_t size = fread(image, 1, CAPACITY + 1, file);
    if (ferror(file))
        fail("read bitstream");
    fclose(file);
    const unsigned char sync[] = {0x7e, 0xaa, 0x99, 0x7e};
    size_t prefix = size < 64 ? size : 64;
    for (size_t i = 0; size <= CAPACITY && i + sizeof(sync) <= prefix; ++i)
        if (memcmp(image + i, sync, sizeof(sync)) == 0)
            return (unsigned)size;
    fputs("Expected an icepack bitstream of at most 8 MiB.\n", stderr);
    exit(EXIT_FAILURE);
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        printf("Usage: %s /dev/gpiochipN image.bin\n"
               "Replaces the boot image in IceZero SPI flash at address zero.\n", argv[0]);
        return EXIT_SUCCESS;
    }
    if (argc != 3) {
        fprintf(stderr, "Usage: %s /dev/gpiochipN image.bin\n", argv[0]);
        return EXIT_FAILURE;
    }

    unsigned char *image = malloc(CAPACITY + 1);
    if (!image)
        fail("allocate bitstream buffer");
    unsigned size = load_image(argv[2], image);

    request_gpio(argv[1]);
    pause_ms();
    begin(0xab);  /* Release flash from deep power-down. */
    end();
    pause_ms();
    begin(0x9f);
    unsigned vendor = transfer(0, 1);
    unsigned family = transfer(0, 1);
    unsigned density = transfer(0, 1);
    end();
    if (vendor == 0 || vendor == 255 || density != 0x17) {
        fprintf(stderr, "Unexpected flash JEDEC ID %02x %02x %02x.\n",
                vendor, family, density);
        return EXIT_FAILURE;
    }

    for (unsigned sector = 0; sector < size; sector += SECTOR) {
        printf("Erasing flash sector at 0x%06x\n", sector);
        write_enable();
        begin(0xd8);
        address_bytes(sector);
        end();
        wait_ready();
        unsigned limit = size - sector > SECTOR ? sector + SECTOR : size;
        for (unsigned page = sector; page < limit; page += PAGE) {
            unsigned count = limit - page > PAGE ? PAGE : limit - page;
            write_enable();
            begin(0x02);
            address_bytes(page);
            for (unsigned i = 0; i < count; ++i)
                transfer(image[page + i], 0);
            end();
            wait_ready();
        }
    }

    begin(0x03);
    address_bytes(0);
    for (unsigned i = 0; i < size; ++i) {
        if (transfer(0, 1) != image[i]) {
            end();
            fprintf(stderr, "Flash verification failed at 0x%06x.\n", i);
            return EXIT_FAILURE;
        }
    }
    end();

    /* Release the shared flash pins before the FPGA drives them as master. */
    struct gpio_v2_line_config boot = {
        .flags = GPIO_V2_LINE_FLAG_INPUT,
        .num_attrs = 2,
        .attrs = {
            {.attr = {.id = GPIO_V2_LINE_ATTR_ID_FLAGS,
                      .flags = GPIO_V2_LINE_FLAG_OUTPUT}, .mask = RESET},
            {.attr = {.id = GPIO_V2_LINE_ATTR_ID_OUTPUT_VALUES,
                      .values = 0}, .mask = RESET},
        },
    };
    if (ioctl(lines, GPIO_V2_LINE_SET_CONFIG_IOCTL, &boot) < 0)
        fail("release flash GPIO");
    output(RESET, RESET);
    for (unsigned attempt = 0; attempt < 1000; ++attempt) {
        if (input(DONE)) {
            close(lines);
            free(image);
            puts("Flash verified and FPGA configured.");
            return EXIT_SUCCESS;
        }
        pause_ms();
    }
    fputs("Flash verified, but FPGA CDONE did not rise.\n", stderr);
    return EXIT_FAILURE;
}
