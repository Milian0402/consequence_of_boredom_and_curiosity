/* Map the existing BLASFEO adapter's zero-on-success initializer. */
extern int rank_vendor_init(void);

int apple_rank_serial(void)
{
    return rank_vendor_init() == 0;
}
