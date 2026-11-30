// Furuta Pendulum Firmware — Seeed Studio XIAO RP2040
// Hardware: 0.9deg NEMA17 (400 steps/rev) + Adafruit TMC2209 (0.05 ohm) + AS5600

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hardware/gpio.h"
#include "hardware/i2c.h"
#include "hardware/sync.h"
#include "hardware/timer.h"
#include "hardware/uart.h"
#include "pico/stdlib.h"

// Pins (XIAO RP2040)
#define PIN_STEP     26  // D0 -> TMC2209 STEP
#define PIN_DIR      27  // D1 -> TMC2209 DIR
#define PIN_EN       28  // D2 -> TMC2209 EN (active-low)
#define PIN_DIAG     29  // D3 -> TMC2209 DIAG (high on stall/fault)
#define PIN_I2C_SDA   6  // D4 -> AS5600 SDA (I2C1, 0x36)
#define PIN_I2C_SCL   7  // D5 -> AS5600 SCL (I2C1)
#define PIN_UART_TX   0  // D6 -> 1k -> TMC2209 UART (UART0)
#define PIN_UART_RX   1  // D7 -> direct -> TMC2209 UART (UART0)
#define PIN_LED_G    16  // Onboard RGB LED (active-low)
#define PIN_LED_R    17
#define PIN_LED_B    25

// Motor & control constants
#define PI_F                3.14159265f
#define TWO_PI_F            6.28318530f
#define STEPS_PER_REV       (400.0f * 16.0f)  // 0.9deg * 1/16 microstepping
#define STEPS_PER_RAD       (STEPS_PER_REV / TWO_PI_F)
#define RAD_PER_STEP        (TWO_PI_F / STEPS_PER_REV)
#define CTRL_DT_US          1000u             // 1 kHz control loop
#define CTRL_DT_S           0.001f

#define MAX_ACCEL           60.0f             // rad/s^2
#define MAX_VEL             15.0f             // rad/s (~143 RPM)
#define BRAKE_ACCEL         40.0f             // rad/s^2 soft-endstop braking
#define ENDSTOP_MARGIN      0.12f             // rad (~7 deg) inside physical stops

#define HOME_VEL            2.0f              // rad/s steady homing speed
#define HOME_ACCEL          12.0f             // rad/s^2 homing ramp
#define HOME_MIN_SPAN       0.30f             // rad minimum valid travel
#define HOME_BLIND_US       250000u           // ignore DIAG during initial ramp
#define HOME_TIMEOUT_US     10000000u

#define ACTIVE_BLIND_US     150000u
#define ACTIVE_STALL_MS     50u               // continuous DIAG high to trip in ACTIVE
#define ACTIVE_STALL_VEL    1.7f              // rad/s min speed for active stall check
#define USB_WATCHDOG_US     300000u

// TMC2209 (Adafruit 0.05 ohm sense resistor, vsense=1 -> I_RMS ~= (CS+1)*0.0568 A)
#define TMC_IRUN            21u               // ~1.25 A RMS
#define TMC_IHOLD           8u                // ~0.51 A RMS
#define TMC_SGTHRS_HOME     60u               // sensitive (trip when SG_RESULT < 120)
#define TMC_SGTHRS_ACTIVE   10u               // crash-only (trip when SG_RESULT < 20)
#define TMC_TCOOLTHRS_HOME  1000u             // >= ~0.74 rad/s
#define TMC_TCOOLTHRS_ACT   450u              // >= ~1.64 rad/s

// USB binary protocol (USB CDC guarantees packet integrity/ordering in hardware)
#define CMD_MAGIC           0xAA55u
#define STATE_MAGIC         0x55AAu

enum { CMD_NONE, CMD_DISABLE, CMD_ACCEL, CMD_HOME, CMD_ZERO_PEND };
enum { MODE_DISABLED, MODE_ACTIVE, MODE_HOMING, MODE_FAULT };
enum {
    FAULT_STALL      = 1u << 0,
    FAULT_TMC_UART   = 1u << 1,
    FAULT_TMC_DRV    = 1u << 2,
    FAULT_AS5600_I2C = 1u << 3,
    FAULT_AS5600_MAG = 1u << 4,
    FAULT_WATCHDOG   = 1u << 5,
    FAULT_SOFT_LIMIT = 1u << 6,
};

typedef struct __attribute__((packed)) {
    uint16_t magic;
    uint8_t  cmd, pad;
    float    accel;
} CmdPacket;

typedef struct __attribute__((packed)) {
    uint16_t magic;
    uint8_t  mode, homed;
    uint32_t timestamp_us;
    float    motor_pos, motor_vel;
    float    pend_pos, pend_vel;
    float    limit_min, limit_max;
    uint32_t drv_status;
    uint16_t sg_result;
    uint8_t  as5600_status, fault_flags;
} StatePacket;

_Static_assert(sizeof(CmdPacket) == 8 && sizeof(StatePacket) == 40, "packet size");

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------
static float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static float wrap_pi(float a) {
    while (a >  PI_F) a -= TWO_PI_F;
    while (a < -PI_F) a += TWO_PI_F;
    return a;
}

static void led_set(bool r, bool g, bool b) {
    gpio_put(PIN_LED_R, !r); gpio_put(PIN_LED_G, !g); gpio_put(PIN_LED_B, !b);
}

// -----------------------------------------------------------------------------
// TMC2209 Single-Wire UART0
// -----------------------------------------------------------------------------
static uint8_t tmc_crc8(const uint8_t *d, size_t n) {
    uint8_t c = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t b = d[i];
        for (int j = 0; j < 8; j++, b >>= 1)
            c = ((c >> 7) ^ (b & 1u)) ? (uint8_t)((c << 1) ^ 0x07u) : (uint8_t)(c << 1);
    }
    return c;
}

static bool uart_read_timeout(uint8_t *buf, size_t n, uint32_t timeout_us) {
    uint64_t end = time_us_64() + timeout_us;
    for (size_t i = 0; i < n; ) {
        if (uart_is_readable(uart0)) buf[i++] = (uint8_t)uart_getc(uart0);
        else if (time_us_64() >= end) return false;
    }
    return true;
}

static void tmc_write(uint8_t reg, uint32_t val) {
    uint8_t tx[8] = { 0x05u, 0, reg | 0x80u, val >> 24, val >> 16, val >> 8, val, 0 };
    tx[7] = tmc_crc8(tx, 7);
    while (uart_is_readable(uart0)) (void)uart_getc(uart0);
    uart_write_blocking(uart0, tx, 8);
    uart_tx_wait_blocking(uart0);
    uint8_t echo[8];
    (void)uart_read_timeout(echo, 8, 2000u);
}

static bool tmc_read(uint8_t reg, uint32_t *out) {
    uint8_t tx[4] = { 0x05u, 0, reg & 0x7Fu, 0 };
    tx[3] = tmc_crc8(tx, 3);
    while (uart_is_readable(uart0)) (void)uart_getc(uart0);
    uart_write_blocking(uart0, tx, 4);
    uart_tx_wait_blocking(uart0);

    uint8_t rx[12];  // 4-byte echo + 8-byte reply
    if (!uart_read_timeout(rx, 12, 4000u)) return false;
    uint8_t *r = rx + 4;
    if (r[0] != 0x05u || r[1] != 0xFFu || r[2] != (reg & 0x7Fu) || tmc_crc8(r, 7) != r[7]) return false;
    *out = ((uint32_t)r[3] << 24) | ((uint32_t)r[4] << 16) | ((uint32_t)r[5] << 8) | r[6];
    return true;
}

static bool tmc_init(void) {
    uint32_t ioin = 0;
    for (int i = 0; i < 3; i++) {
        if (tmc_read(0x06u, &ioin) && (ioin >> 24) == 0x21u) break;
        sleep_ms(10);
    }
    if ((ioin >> 24) != 0x21u) return false;

    tmc_write(0x01u, 0x07u);                                                       // GSTAT: clear flags
    tmc_write(0x00u, (1u << 6) | (1u << 7) | (1u << 8));                           // GCONF: StealthChop + UART + MRES
    tmc_write(0x6Cu, 3u | (5u << 4) | (2u << 15) | (1u << 17) | (4u << 24) | (1u << 28)); // CHOPCONF: vsense=1, 1/16, intpol
    tmc_write(0x10u, TMC_IHOLD | (TMC_IRUN << 8) | (6u << 16));                    // IHOLD_IRUN
    tmc_write(0x11u, 20u);                                                         // TPOWERDOWN
    tmc_write(0x13u, 0u);                                                          // TPWMTHRS: always StealthChop
    tmc_write(0x14u, TMC_TCOOLTHRS_HOME);                                          // TCOOLTHRS
    tmc_write(0x40u, TMC_SGTHRS_HOME);                                             // SGTHRS
    return true;
}

// -----------------------------------------------------------------------------
// AS5600 I2C1 (address 0x36)
// -----------------------------------------------------------------------------
static bool as5600_read(uint8_t reg, uint8_t *buf, size_t n) {
    return i2c_write_timeout_us(i2c1, 0x36, &reg, 1, true, 1000u) == 1 &&
           i2c_read_timeout_us(i2c1, 0x36, buf, n, false, 1000u) == (int)n;
}

// -----------------------------------------------------------------------------
// Hardware-Alarm Step Generator (1 us resolution, exact step counter)
// -----------------------------------------------------------------------------
static volatile int32_t  g_steps = 0;
static volatile uint32_t g_step_us = 0;
static volatile int8_t   g_step_dir = 0;
static volatile bool     g_alarm_on = false;
static volatile uint64_t g_next_step_us = 0;

static void arm_step_alarm(uint64_t target) {
    g_next_step_us = target;
    while (hardware_alarm_set_target(0, from_us_since_boot(target))) {
        target = time_us_64() + 10u;
        g_next_step_us = target;
    }
}

static void step_alarm_cb(uint alarm_num) {
    (void)alarm_num;
    uint32_t period = g_step_us;
    int8_t dir = g_step_dir;
    if (!period || !dir) { g_alarm_on = false; return; }

    gpio_put(PIN_DIR, dir > 0);
    busy_wait_us_32(1u);
    gpio_put(PIN_STEP, 1);
    g_steps += dir;
    busy_wait_us_32(2u);
    gpio_put(PIN_STEP, 0);
    arm_step_alarm(time_us_64() + period);
}

static void stepper_set_vel(float vel_rad_s) {
    float sps = vel_rad_s * STEPS_PER_RAD;
    float abs_sps = fabsf(sps);

    uint32_t irq = save_and_disable_interrupts();
    if (abs_sps < 5.0f) {
        g_step_us = 0; g_step_dir = 0; g_alarm_on = false;
        hardware_alarm_cancel(0);
    } else {
        uint32_t period = (uint32_t)clampf(1000000.0f / abs_sps, 45.0f, 100000.0f);
        g_step_dir = (sps > 0.0f) ? 1 : -1;
        g_step_us = period;
        uint64_t now = time_us_64();
        if (!g_alarm_on || g_next_step_us > now + period) {
            g_alarm_on = true;
            hardware_alarm_cancel(0);
            arm_step_alarm(now + period);
        }
    }
    restore_interrupts(irq);
}

// -----------------------------------------------------------------------------
// Robot State & Control (1 kHz)
// -----------------------------------------------------------------------------
enum { HOME_SEEK_NEG, HOME_SEEK_POS, HOME_CENTER };

static uint8_t  g_mode = MODE_DISABLED, g_homed = 0, g_faults = 0, g_as5600_status = 0;
static uint16_t g_sg_result = 0, g_diag_ms = 0;
static uint32_t g_drv_status = 0;

static float    g_vel = 0.0f, g_accel = 0.0f;
static int32_t  g_phys_min = 0, g_phys_max = 0;
static float    g_soft_min = -PI_F, g_soft_max = PI_F;

static float    g_pend_zero = 0.0f, g_pend_pos = 0.0f, g_pend_vel = 0.0f;
static bool     g_pend_init = false;

static uint64_t g_last_cmd_us = 0, g_active_us = 0, g_home_us = 0;
static uint8_t  g_home_phase = HOME_SEEK_NEG;
static int32_t  g_home_min = 0;

static void stop_motor(uint8_t new_mode, uint8_t add_fault, bool clear_faults) {
    g_mode = new_mode;
    g_vel = g_accel = 0.0f;
    g_diag_ms = 0;
    stepper_set_vel(0.0f);
    gpio_put(PIN_EN, 1);  // disable driver (active-low)
    if (clear_faults) g_faults &= (uint8_t)(FAULT_TMC_UART | FAULT_AS5600_I2C | FAULT_AS5600_MAG);
    g_faults |= add_fault;
}

static void ramp_vel(float target, float max_a) {
    g_vel += clampf(target - g_vel, -max_a * CTRL_DT_S, max_a * CTRL_DT_S);
    stepper_set_vel(g_vel);
}

static void update_homing(uint64_t now) {
    uint64_t elapsed = now - g_home_us;
    if (elapsed > HOME_TIMEOUT_US) { stop_motor(MODE_FAULT, FAULT_STALL, false); return; }

    bool stall = elapsed > HOME_BLIND_US && fabsf(g_vel) >= 0.8f * HOME_VEL && gpio_get(PIN_DIAG);

    if (g_home_phase == HOME_SEEK_NEG) {
        ramp_vel(-HOME_VEL, HOME_ACCEL);
        if (stall) {
            g_vel = 0.0f; stepper_set_vel(0.0f);
            g_home_min = g_steps;
            g_home_phase = HOME_SEEK_POS;
            g_home_us = now;
        }
    } else if (g_home_phase == HOME_SEEK_POS) {
        ramp_vel(+HOME_VEL, HOME_ACCEL);
        if (stall) {
            g_vel = 0.0f; stepper_set_vel(0.0f);
            int32_t hmax = g_steps;
            if (hmax - g_home_min < (int32_t)(HOME_MIN_SPAN * STEPS_PER_RAD)) {
                stop_motor(MODE_FAULT, FAULT_STALL, false);
                return;
            }
            int32_t center = (g_home_min + hmax) / 2;
            g_steps = hmax - center;
            g_phys_min = g_home_min - center;
            g_phys_max = hmax - center;
            float span = (float)(g_phys_max - g_phys_min) * RAD_PER_STEP;
            float margin = fminf(ENDSTOP_MARGIN, span * 0.2f);
            g_soft_min = (float)g_phys_min * RAD_PER_STEP + margin;
            g_soft_max = (float)g_phys_max * RAD_PER_STEP - margin;
            g_home_phase = HOME_CENTER;
            g_home_us = now;
        }
    } else {
        float pos = (float)g_steps * RAD_PER_STEP;
        if (fabsf(pos) <= 0.01f && fabsf(g_vel) <= 0.2f) {
            g_homed = 1;
            stop_motor(MODE_DISABLED, 0, true);
            return;
        }
        float v = fminf(HOME_VEL, sqrtf(2.0f * HOME_ACCEL * fabsf(pos)));
        ramp_vel(pos > 0.0f ? -v : v, HOME_ACCEL);
    }
}

static void update_active(uint64_t now) {
    if (now - g_last_cmd_us > USB_WATCHDOG_US) { stop_motor(MODE_FAULT, FAULT_WATCHDOG, false); return; }

    float pos = (float)g_steps * RAD_PER_STEP;

    // Backup StallGuard crash detector (debounced) + endstop recalibration
    if (now - g_active_us > ACTIVE_BLIND_US && fabsf(g_vel) >= ACTIVE_STALL_VEL && gpio_get(PIN_DIAG)) {
        if (++g_diag_ms >= ACTIVE_STALL_MS) {
            if (g_homed && g_vel > 0.0f && pos > 0.0f) g_steps = g_phys_max;
            if (g_homed && g_vel < 0.0f && pos < 0.0f) g_steps = g_phys_min;
            stop_motor(MODE_FAULT, FAULT_STALL, false);
            return;
        }
    } else {
        g_diag_ms = 0;
    }

    float a = clampf(g_accel, -MAX_ACCEL, MAX_ACCEL);
    g_faults &= (uint8_t)~FAULT_SOFT_LIMIT;

    // Active-braking soft endstops
    if (g_homed) {
        float d_brake = (g_vel * g_vel) / (2.0f * BRAKE_ACCEL);
        if (g_vel > 0.0f && (g_soft_max - pos) <= d_brake) { a = -BRAKE_ACCEL; g_faults |= FAULT_SOFT_LIMIT; }
        if (g_vel < 0.0f && (pos - g_soft_min) <= d_brake) { a = +BRAKE_ACCEL; g_faults |= FAULT_SOFT_LIMIT; }
    }

    g_vel = clampf(g_vel + a * CTRL_DT_S, -MAX_VEL, MAX_VEL);
    if (g_homed) {
        if (pos >= g_soft_max && g_vel > 0.0f) { g_vel = 0.0f; g_faults |= FAULT_SOFT_LIMIT; }
        if (pos <= g_soft_min && g_vel < 0.0f) { g_vel = 0.0f; g_faults |= FAULT_SOFT_LIMIT; }
    }
    stepper_set_vel(g_vel);
}

static void poll_sensors(uint32_t tick) {
    uint8_t b[2];
    if (as5600_read(0x0Cu, b, 2)) {
        g_faults &= (uint8_t)~FAULT_AS5600_I2C;
        float raw = (float)(((b[0] & 0x0Fu) << 8) | b[1]) * (TWO_PI_F / 4096.0f);
        if (!g_pend_init) { g_pend_zero = raw; g_pend_init = true; }
        float pos = wrap_pi(raw - g_pend_zero);
        g_pend_vel = 0.75f * g_pend_vel + 0.25f * (wrap_pi(pos - g_pend_pos) / CTRL_DT_S);
        g_pend_pos = pos;
    } else {
        g_faults |= FAULT_AS5600_I2C;
    }

    if ((tick % 100u) == 0u && as5600_read(0x0Bu, b, 1)) {
        g_as5600_status = b[0];
        if (b[0] & (1u << 5)) g_faults &= (uint8_t)~FAULT_AS5600_MAG;
        else g_faults |= FAULT_AS5600_MAG;
    }

    // Alternate SG_RESULT and DRV_STATUS every 25 ms (~20 Hz each)
    if ((tick % 25u) == 0u) {
        uint32_t val = 0;
        if (((tick / 25u) & 1u) == 0u) {
            if (tmc_read(0x41u, &val)) { g_sg_result = (uint16_t)(val & 0x3FFu); g_faults &= (uint8_t)~FAULT_TMC_UART; }
            else g_faults |= FAULT_TMC_UART;
        } else {
            if (tmc_read(0x6Fu, &val)) {
                g_drv_status = val;
                g_faults &= (uint8_t)~FAULT_TMC_UART;
                if (val & 0x3Eu) stop_motor(MODE_FAULT, FAULT_TMC_DRV, false);
                else g_faults &= (uint8_t)~FAULT_TMC_DRV;
            } else {
                g_faults |= FAULT_TMC_UART;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// USB CDC Protocol
// -----------------------------------------------------------------------------
static void handle_cmd(const CmdPacket *cmd, uint64_t now) {
    g_last_cmd_us = now;

    if (cmd->cmd == CMD_DISABLE) {
        stop_motor(MODE_DISABLED, 0, true);
    } else if (cmd->cmd == CMD_ACCEL) {
        if (g_mode == MODE_DISABLED) {
            g_faults &= (uint8_t)~(FAULT_STALL | FAULT_WATCHDOG | FAULT_SOFT_LIMIT);
            g_mode = MODE_ACTIVE;
            g_active_us = now;
            g_diag_ms = 0;
            tmc_write(0x14u, TMC_TCOOLTHRS_ACT);
            tmc_write(0x40u, TMC_SGTHRS_ACTIVE);
            gpio_put(PIN_EN, 0);
        }
        if (g_mode == MODE_ACTIVE) g_accel = clampf(cmd->accel, -MAX_ACCEL, MAX_ACCEL);
    } else if (cmd->cmd == CMD_HOME) {
        g_faults &= (uint8_t)~(FAULT_STALL | FAULT_WATCHDOG | FAULT_SOFT_LIMIT);
        g_homed = 0; g_mode = MODE_HOMING; g_home_phase = HOME_SEEK_NEG;
        g_home_us = now; g_vel = g_accel = 0.0f; g_diag_ms = 0;
        tmc_write(0x14u, TMC_TCOOLTHRS_HOME);
        tmc_write(0x40u, TMC_SGTHRS_HOME);
        stepper_set_vel(0.0f);
        gpio_put(PIN_EN, 0);
    } else if (cmd->cmd == CMD_ZERO_PEND) {
        uint8_t b[2];
        if (as5600_read(0x0Cu, b, 2)) {
            g_pend_zero = (float)(((b[0] & 0x0Fu) << 8) | b[1]) * (TWO_PI_F / 4096.0f);
            g_pend_pos = g_pend_vel = 0.0f; g_pend_init = true;
        }
    }

    StatePacket s = {
        .magic = STATE_MAGIC, .mode = g_mode, .homed = g_homed,
        .timestamp_us = time_us_32(),
        .motor_pos = (float)g_steps * RAD_PER_STEP, .motor_vel = g_vel,
        .pend_pos = g_pend_pos, .pend_vel = g_pend_vel,
        .limit_min = g_soft_min, .limit_max = g_soft_max,
        .drv_status = g_drv_status, .sg_result = g_sg_result,
        .as5600_status = g_as5600_status, .fault_flags = g_faults,
    };
    fwrite(&s, 1, sizeof(s), stdout);
    fflush(stdout);
}

static void poll_usb(uint64_t now) {
    static uint8_t buf[sizeof(CmdPacket)];
    static size_t n = 0;
    int ch;
    while ((ch = getchar_timeout_us(0)) != PICO_ERROR_TIMEOUT) {
        uint8_t b = (uint8_t)ch;
        if (n == 0) { if (b == (CMD_MAGIC & 0xFFu)) buf[n++] = b; continue; }
        if (n == 1) { n = (b == (CMD_MAGIC >> 8)) ? (buf[1] = b, 2) : (b == (CMD_MAGIC & 0xFFu)); continue; }
        buf[n++] = b;
        if (n == sizeof(CmdPacket)) {
            CmdPacket cmd;
            memcpy(&cmd, buf, sizeof(cmd));
            n = 0;
            handle_cmd(&cmd, now);
        }
    }
}

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------
int main(void) {
    stdio_init_all();

    const uint out_pins[] = { PIN_LED_R, PIN_LED_G, PIN_LED_B, PIN_STEP, PIN_DIR, PIN_EN };
    for (size_t i = 0; i < sizeof(out_pins) / sizeof(out_pins[0]); i++) {
        gpio_init(out_pins[i]);
        gpio_set_dir(out_pins[i], GPIO_OUT);
    }
    gpio_put(PIN_EN, 1);
    led_set(false, false, true);

    gpio_init(PIN_DIAG); gpio_set_dir(PIN_DIAG, GPIO_IN); gpio_pull_down(PIN_DIAG);
    hardware_alarm_claim(0);
    hardware_alarm_set_callback(0, step_alarm_cb);

    i2c_init(i2c1, 400000u);
    gpio_set_function(PIN_I2C_SDA, GPIO_FUNC_I2C); gpio_pull_up(PIN_I2C_SDA);
    gpio_set_function(PIN_I2C_SCL, GPIO_FUNC_I2C); gpio_pull_up(PIN_I2C_SCL);

    uart_init(uart0, 115200u);
    gpio_set_function(PIN_UART_TX, GPIO_FUNC_UART);
    gpio_set_function(PIN_UART_RX, GPIO_FUNC_UART);
    uart_set_fifo_enabled(uart0, true);

    sleep_ms(50);
    if (!tmc_init()) g_faults |= FAULT_TMC_UART;

    uint64_t next_us = time_us_64();
    uint32_t tick = 0;

    while (true) {
        uint64_t now = time_us_64();
        poll_usb(now);
        if (now < next_us) continue;

        next_us = (now > next_us + 5000u) ? (now + CTRL_DT_US) : (next_us + CTRL_DT_US);
        poll_sensors(++tick);

        if (g_mode == MODE_HOMING)      update_homing(now);
        else if (g_mode == MODE_ACTIVE) update_active(now);

        if ((tick % 50u) == 0u) {
            led_set(g_mode == MODE_HOMING || g_mode == MODE_FAULT,
                    g_mode == MODE_ACTIVE || g_mode == MODE_HOMING,
                    g_mode == MODE_DISABLED);
        }
    }
}
